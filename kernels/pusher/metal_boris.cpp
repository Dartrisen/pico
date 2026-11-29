#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION

#include "metal_boris.hpp"

#include "rules_cc/cc/runfiles/runfiles.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mach-o/dyld.h>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

using rules_cc::cc::runfiles::Runfiles;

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

std::string resolve_metallib_path()
{
    if (const char* env = std::getenv("PICO_METAL_LIBRARY"))
        return env;

    char     exe_path[1024];
    uint32_t size = sizeof(exe_path);
    _NSGetExecutablePath(exe_path, &size);

    std::string               error{};
    std::unique_ptr<Runfiles> runfiles(Runfiles::Create(exe_path, &error));
    if (!runfiles)
        runfiles.reset(Runfiles::CreateForTest(&error));

    if (!runfiles)
        throw std::runtime_error("Bazel runfiles init failed: " + error);

    return runfiles->Rlocation("pico/kernels/pusher/boris.metallib");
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

    mutable std::shared_mutex          resize_mutex;
    mutable NS::SharedPtr<MTL::Buffer> buffer;
    mutable std::size_t                capacity{0};

    mutable std::vector<StagedBlock> blocks;
    mutable std::atomic<std::size_t> staged_particles{0};
    mutable std::atomic<std::size_t> staged_blocks{0};
    mutable std::atomic<float>       step_dt{0.0f};
};

template <std::size_t BLOCK_SIZE>
MetalRelativisticBorisPusher<BLOCK_SIZE>::MetalRelativisticBorisPusher() : state_(std::make_unique<StagingState>())
{
    device_ = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    if (!device_)
        throw std::runtime_error("Metal GPU device is unavailable.");

    command_queue_ = NS::TransferPtr(device_->newCommandQueue());
    if (!command_queue_)
        throw std::runtime_error("Could not create Metal command queue.");

    const std::string metallib_path = resolve_metallib_path();
    NS::Error*        error         = nullptr;
    auto              path          = NS::RetainPtr(NS::String::string(metallib_path.c_str(), NS::UTF8StringEncoding));

    auto library = NS::TransferPtr(device_->newLibrary(path.get(), &error));
    if (!library)
    {
        std::string message = "Could not load metallib from resolved path: " + metallib_path;
        if (error && error->localizedDescription())
            message += " (" + std::string(error->localizedDescription()->utf8String()) + ")";
        throw std::runtime_error(message);
    }

    auto fn_name = NS::RetainPtr(NS::String::string("relativistic_boris_push", NS::UTF8StringEncoding));
    auto kernel  = NS::TransferPtr(library->newFunction(fn_name.get()));

    if (!kernel)
        throw std::runtime_error("Could not find shader function 'relativistic_boris_push' in metallib.");

    pipeline_state_ = NS::TransferPtr(device_->newComputePipelineState(kernel.get(), &error));
    if (!pipeline_state_)
        throw std::runtime_error("Could not create Metal compute pipeline state.");

    state_->capacity = align_up(kInitialCapacity, std::max<std::size_t>(BLOCK_SIZE, 64));
    state_->buffer   = NS::TransferPtr(device_->newBuffer(kNumPlanes * state_->capacity * sizeof(float), MTL::ResourceStorageModeShared));
    if (!state_->buffer)
        throw std::runtime_error("Failed to allocate shared Metal particle staging buffer.");

    state_->blocks.resize(kInitialBlocks);
}

template <std::size_t BLOCK_SIZE>
MetalRelativisticBorisPusher<BLOCK_SIZE>::~MetalRelativisticBorisPusher() = default;

template <std::size_t BLOCK_SIZE>
MetalRelativisticBorisPusher<BLOCK_SIZE>::MetalRelativisticBorisPusher(MetalRelativisticBorisPusher&&) noexcept = default;

template <std::size_t BLOCK_SIZE>
MetalRelativisticBorisPusher<BLOCK_SIZE>& MetalRelativisticBorisPusher<BLOCK_SIZE>::operator=(MetalRelativisticBorisPusher&&) noexcept = default;

template <std::size_t BLOCK_SIZE>
void MetalRelativisticBorisPusher<BLOCK_SIZE>::push_block(particle::ParticleBlock<BLOCK_SIZE>& pb, const FieldScratch<BLOCK_SIZE>& fs, float dt, float q_over_m) const
{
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
}

template <std::size_t BLOCK_SIZE>
void MetalRelativisticBorisPusher<BLOCK_SIZE>::sync() const
{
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