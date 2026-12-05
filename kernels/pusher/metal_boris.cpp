#include "metal_boris.hpp"

#include "kernels/metal/metal_context.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <vector>

namespace kernels::pusher
{

namespace
{

constexpr std::size_t kNumPlanes       = 12; // dx_out, mom_x/y/z, inv_gamma, q_over_m, Ex/Ey/Ez, Bx/By/Bz
constexpr std::size_t kInitialCapacity = 262144;
constexpr std::size_t kInitialBlocks   = 4096;

constexpr std::size_t align_up(std::size_t value, std::size_t alignment) noexcept
{
    return ((value + alignment - 1) / alignment) * alignment;
}

} // namespace

template <std::size_t BLOCK_SIZE>
struct MetalRelativisticBorisPusher<BLOCK_SIZE>::StagingState
{
    struct StagedBlock
    {
        particle::ParticleBlock<BLOCK_SIZE>* pb{nullptr};
        std::size_t                          offset{0};
        std::size_t                          count{0};
    };

    // clang-format off
    #if defined(__APPLE__)
    mutable std::shared_mutex          resize_mutex;
    mutable NS::SharedPtr<MTL::Buffer> buffer;
    mutable std::size_t                capacity{0};
    #endif
    // clang-format on

    mutable std::vector<StagedBlock> blocks;
    mutable std::atomic<std::size_t> staged_particles{0};
    mutable std::atomic<std::size_t> staged_blocks{0};
    mutable std::atomic<float>       step_dt{0.0f};
};

template <std::size_t BLOCK_SIZE>
MetalRelativisticBorisPusher<BLOCK_SIZE>::MetalRelativisticBorisPusher() : state_(std::make_unique<StagingState>())
{
    // clang-format off
    #if defined(__APPLE__)
    auto& ctx       = kernels::metal_backend::MetalContext::instance();
    device_         = ctx.device();
    command_queue_  = ctx.queue();
    pipeline_state_ = ctx.load_pipeline("pico/kernels/pusher/boris.metallib", "relativistic_boris_push");

    state_->capacity = align_up(kInitialCapacity, std::max<std::size_t>(BLOCK_SIZE, 64));
    state_->buffer   = NS::TransferPtr(device_->newBuffer(kNumPlanes * state_->capacity * sizeof(float), MTL::ResourceStorageModeShared));
    if (!state_->buffer)
    {
        throw std::runtime_error("Failed to allocate shared Metal particle staging buffer.");
    }
    #endif
    // clang-format on

    state_->blocks.resize(kInitialBlocks);
}

template <std::size_t BLOCK_SIZE>
MetalRelativisticBorisPusher<BLOCK_SIZE>::~MetalRelativisticBorisPusher() = default;

template <std::size_t BLOCK_SIZE>
MetalRelativisticBorisPusher<BLOCK_SIZE>::MetalRelativisticBorisPusher(MetalRelativisticBorisPusher&&) noexcept = default;

template <std::size_t BLOCK_SIZE>
MetalRelativisticBorisPusher<BLOCK_SIZE>& MetalRelativisticBorisPusher<BLOCK_SIZE>::operator=(MetalRelativisticBorisPusher&&) noexcept = default;

// clang-format off
#if defined(__APPLE__)
template <std::size_t BLOCK_SIZE>
void MetalRelativisticBorisPusher<BLOCK_SIZE>::encode(MTL::ComputeCommandEncoder* encoder, pico::metal_data::MetalParticleBuffer<BLOCK_SIZE>& particles, float dt) const
{
    if (particles.active_count == 0)
    {
        return;
    }

    const uint32_t active_count = static_cast<uint32_t>(particles.active_count);

    encoder->setComputePipelineState(pipeline_state_.get());
    encoder->setBuffer(particles.dx_step.buffer(), 0, 0);
    encoder->setBuffer(particles.mom_x.buffer(), 0, 1);
    encoder->setBuffer(particles.mom_y.buffer(), 0, 2);
    encoder->setBuffer(particles.mom_z.buffer(), 0, 3);
    encoder->setBuffer(particles.inv_gamma.buffer(), 0, 4);
    encoder->setBuffer(particles.q_over_m.buffer(), 0, 5);

    encoder->setBuffer(particles.scratch_Ex.buffer(), 0, 6);
    encoder->setBuffer(particles.scratch_Ey.buffer(), 0, 7);
    encoder->setBuffer(particles.scratch_Ez.buffer(), 0, 8);
    encoder->setBuffer(particles.scratch_Bx.buffer(), 0, 9);
    encoder->setBuffer(particles.scratch_By.buffer(), 0, 10);
    encoder->setBuffer(particles.scratch_Bz.buffer(), 0, 11);

    encoder->setBytes(&dt, sizeof(dt), 12);
    encoder->setBytes(&active_count, sizeof(active_count), 13);

    const NS::UInteger threads_per_group = std::min<NS::UInteger>(256, pipeline_state_->maxTotalThreadsPerThreadgroup());
    const NS::UInteger threadgroups      = (active_count + threads_per_group - 1) / threads_per_group;

    encoder->dispatchThreadgroups(MTL::Size::Make(threadgroups, 1, 1), MTL::Size::Make(threads_per_group, 1, 1));
}
#endif
// clang-format on

template <std::size_t BLOCK_SIZE>
void MetalRelativisticBorisPusher<BLOCK_SIZE>::push_block(particle::ParticleBlock<BLOCK_SIZE>& pb, const FieldScratch<BLOCK_SIZE>& fs, float dt, float q_over_m) const
{
    // clang-format off
    #if defined(__APPLE__)
    if (pb.activeCount == 0)
        return;

    const std::size_t count = pb.activeCount;
    const std::size_t bytes = count * sizeof(float);

    state_->step_dt.store(dt, std::memory_order_relaxed);

    std::shared_lock<std::shared_mutex> read_lock(state_->resize_mutex);

    const std::size_t offset  = state_->staged_particles.fetch_add(count, std::memory_order_relaxed);
    const std::size_t blk_idx = state_->staged_blocks.fetch_add(1, std::memory_order_relaxed);

    if (offset + count > state_->capacity || blk_idx >= state_->blocks.size())
    {
        read_lock.unlock();
        {
            std::unique_lock<std::shared_mutex> write_lock(state_->resize_mutex);

            if (offset + count > state_->capacity)
            {
                const std::size_t old_cap = state_->capacity;
                const std::size_t new_cap = align_up(std::max(old_cap * 2, offset + count), std::max<std::size_t>(BLOCK_SIZE, 64));

                auto new_buf = NS::TransferPtr(device_->newBuffer(kNumPlanes * new_cap * sizeof(float), MTL::ResourceStorageModeShared));
                if (!new_buf)
                    throw std::runtime_error("Failed to grow shared Metal particle staging buffer.");

                const std::size_t valid_count = std::min(state_->staged_particles.load(std::memory_order_relaxed), old_cap);
                if (state_->buffer && valid_count > 0)
                {
                    const float* old_base = static_cast<const float*>(state_->buffer->contents());
                    float*       new_base = static_cast<float*>(new_buf->contents());
                    for (std::size_t plane = 0; plane < kNumPlanes; ++plane)
                    {
                        std::memcpy(new_base + plane * new_cap, old_base + plane * old_cap, valid_count * sizeof(float));
                    }
                }

                state_->buffer   = std::move(new_buf);
                state_->capacity = new_cap;
            }

            if (blk_idx >= state_->blocks.size())
            {
                state_->blocks.resize(std::max(state_->blocks.size() * 2, blk_idx + 1));
            }
        }
        read_lock.lock();
    }

    const std::size_t cap  = state_->capacity;
    float*            base = static_cast<float*>(state_->buffer->contents());

    std::memcpy(base + 1 * cap + offset, pb.momentum_x.data(), bytes);
    std::memcpy(base + 2 * cap + offset, pb.momentum_y.data(), bytes);
    std::memcpy(base + 3 * cap + offset, pb.momentum_z.data(), bytes);
    std::fill_n(base + 5 * cap + offset, count, q_over_m);

    std::memcpy(base + 6 * cap + offset, fs.Ex.data(), bytes);
    std::memcpy(base + 7 * cap + offset, fs.Ey.data(), bytes);
    std::memcpy(base + 8 * cap + offset, fs.Ez.data(), bytes);
    std::memcpy(base + 9 * cap + offset, fs.Bx.data(), bytes);
    std::memcpy(base + 10 * cap + offset, fs.By.data(), bytes);
    std::memcpy(base + 11 * cap + offset, fs.Bz.data(), bytes);

    state_->blocks[blk_idx] = typename StagingState::StagedBlock{&pb, offset, count};
    #else
    (void)pb;
    (void)fs;
    (void)dt;
    (void)q_over_m;
    #endif
    // clang-format on
}

template <std::size_t BLOCK_SIZE>
void MetalRelativisticBorisPusher<BLOCK_SIZE>::sync() const
{
    // clang-format off
    #if defined(__APPLE__)
    const std::size_t total_particles = state_->staged_particles.load(std::memory_order_acquire);
    const std::size_t total_blocks    = state_->staged_blocks.load(std::memory_order_acquire);

    if (total_particles == 0 || total_blocks == 0)
    {
        state_->staged_particles.store(0, std::memory_order_relaxed);
        state_->staged_blocks.store(0, std::memory_order_relaxed);
        return;
    }

    const std::size_t cap         = state_->capacity;
    const std::size_t plane_bytes = cap * sizeof(float);
    const float       dt          = state_->step_dt.load(std::memory_order_relaxed);
    const uint32_t    count_u32   = static_cast<uint32_t>(total_particles);

    MTL::CommandBuffer*         command = command_queue_->commandBuffer();
    MTL::ComputeCommandEncoder* encoder = command->computeCommandEncoder();

    encoder->setComputePipelineState(pipeline_state_.get());

    MTL::Buffer* buf = state_->buffer.get();
    for (NS::UInteger i = 0; i < kNumPlanes; ++i)
    {
        encoder->setBuffer(buf, i * plane_bytes, i);
    }

    encoder->setBytes(&dt, sizeof(dt), 12);
    encoder->setBytes(&count_u32, sizeof(count_u32), 13);

    const NS::UInteger threads_per_group = std::min<NS::UInteger>(256, pipeline_state_->maxTotalThreadsPerThreadgroup());
    const NS::UInteger threadgroups      = (count_u32 + threads_per_group - 1) / threads_per_group;

    encoder->dispatchThreadgroups(MTL::Size::Make(threadgroups, 1, 1), MTL::Size::Make(threads_per_group, 1, 1));
    encoder->endEncoding();

    command->commit();
    command->waitUntilCompleted();

    if (command->status() == MTL::CommandBufferStatusError)
    {
        state_->staged_particles.store(0, std::memory_order_relaxed);
        state_->staged_blocks.store(0, std::memory_order_relaxed);
        throw std::runtime_error("Metal compute command buffer failed during relativistic_boris_push.");
    }

    const float* base      = static_cast<const float*>(buf->contents());
    const float* dx_out    = base + 0 * cap;
    const float* mom_x     = base + 1 * cap;
    const float* mom_y     = base + 2 * cap;
    const float* mom_z     = base + 3 * cap;
    const float* inv_gamma = base + 4 * cap;

    // clang-format off
    #pragma omp parallel for schedule(static) if (total_blocks >= 64)
    // clang-format on
    for (std::size_t b = 0; b < total_blocks; ++b)
    {
        const auto&       sb    = state_->blocks[b];
        auto&             pb    = *sb.pb;
        const std::size_t off   = sb.offset;
        const std::size_t count = sb.count;
        const std::size_t bytes = count * sizeof(float);

        for (std::size_t i = 0; i < count; ++i)
        {
            pb.position_x[i] += static_cast<double>(dx_out[off + i]);
        }

        std::memcpy(pb.momentum_x.data(), mom_x + off, bytes);
        std::memcpy(pb.momentum_y.data(), mom_y + off, bytes);
        std::memcpy(pb.momentum_z.data(), mom_z + off, bytes);
        std::memcpy(pb.inv_gamma.data(), inv_gamma + off, bytes);
    }

    state_->staged_particles.store(0, std::memory_order_relaxed);
    state_->staged_blocks.store(0, std::memory_order_relaxed);
#endif
    // clang-format on
}

template class MetalRelativisticBorisPusher<64>;
template class MetalRelativisticBorisPusher<128>;
template class MetalRelativisticBorisPusher<256>;
template class MetalRelativisticBorisPusher<512>;
template class MetalRelativisticBorisPusher<1024>;
template class MetalRelativisticBorisPusher<2048>;
template class MetalRelativisticBorisPusher<4096>;
template class MetalRelativisticBorisPusher<8192>;

} // namespace kernels::pusher