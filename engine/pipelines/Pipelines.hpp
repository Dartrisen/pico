#pragma once

#include "data/field/include/field_em.hpp"
#include "data/field/include/field_system.hpp"
#include "data/particle/include/particle_system.hpp"
#include "engine/perf/LocalityProfiler.hpp"
#include "engine/perf/PipelineProfiler.hpp"

// clang-format off
#if defined(__APPLE__)
#include "data/metal/metal_storage.hpp"
#include "kernels/metal/metal_context.hpp"
#include <Metal/Metal.hpp>
#endif
// clang-format on

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace pico::pipeline
{

template <std::size_t BLOCK_SIZE>
struct PipelineContext
{
    std::vector<particle::ParticleSystem<BLOCK_SIZE>>& species;
    const std::vector<std::size_t>&                    species_ppc;
    const EMFields<BLOCK_SIZE>&                        fields;
    std::vector<FieldSystem<BLOCK_SIZE>>&              thread_currents;
    std::vector<FieldScratch<BLOCK_SIZE>>&             thread_scratch;
    std::vector<pico::diagnostics::LocalityMetrics>&   thread_metrics;
    const Grid&                                        grid;
    double                                             dt;
    pico::perf::PipelineProfiler&                      profiler;
    bool                                               enable_profiling;
    bool                                               enable_locality;
    // clang-format off
    #if defined(__APPLE__)
    pico::metal_data::MetalParticleBuffer<BLOCK_SIZE>* metal_particles{nullptr};
    pico::metal_data::MetalFieldBuffer<BLOCK_SIZE>*    metal_fields{nullptr};
    #endif
    // clang-format on
};

// clang-format off
#if defined(__APPLE__)
template <typename GatherT, typename PusherT, typename DepositT, typename ParticleBoundaryT, std::size_t BLOCK_SIZE>
concept FullGpuParticlePipeline = requires(const GatherT& g, const PusherT& p, const DepositT& d, const ParticleBoundaryT& b,
                                           MTL::ComputeCommandEncoder* enc, pico::metal_data::MetalParticleBuffer<BLOCK_SIZE>& mp,
                                           pico::metal_data::MetalFieldBuffer<BLOCK_SIZE>& mf, const Grid& grid, float dt)
{
    g.encode_gpu(enc, mp, mf, grid);
    p.encode_gpu(enc, mp, dt);
    d.encode_gpu(enc, mp, mf, grid, dt);
    b.encode_gpu(enc, mp, grid);
};
#endif
// clang-format on

struct CpuFusedPipeline
{
    template <std::size_t BLOCK_SIZE, typename GatherT, typename PusherT, typename ParticleBoundaryT, typename DepositT>
    static void execute(PipelineContext<BLOCK_SIZE>& ctx, GatherT& gather, PusherT& pusher, ParticleBoundaryT& particle_boundary, DepositT& deposit)
    {
        // clang-format off
        #pragma omp parallel
        // clang-format on
        {
            const int tid            = omp_get_thread_num();
            auto&     thread_current = ctx.thread_currents[tid];
            auto&     thread_scratch = ctx.thread_scratch[tid];
            auto&     thread_metrics = ctx.thread_metrics[tid];

            thread_current.zero_out();
            thread_metrics.reset();

            const float dt_f = static_cast<float>(ctx.dt);

            for (std::size_t s = 0; s < ctx.species.size(); ++s)
            {
                auto&             species  = ctx.species[s];
                const std::size_t ppc      = ctx.species_ppc[s];
                const float       q        = species.base_charge();
                const float       q_over_m = q / species.base_mass();

                // clang-format off
                #pragma omp for schedule(static) nowait
                // clang-format on
                for (auto& block : species)
                {
                    const uint64_t t0 = ctx.enable_profiling ? pico::perf::read_cpu_ticks() : 0;
                    gather.gather_block(block, ctx.fields, ctx.grid, thread_scratch);

                    const uint64_t t1 = ctx.enable_profiling ? pico::perf::read_cpu_ticks() : 0;
                    pusher.push_block(block, thread_scratch, dt_f, q_over_m);

                    particle_boundary.apply(block, ctx.grid);

                    const uint64_t t2 = ctx.enable_profiling ? pico::perf::read_cpu_ticks() : 0;
                    deposit.deposit_block(block, thread_current, ctx.grid, dt_f, static_cast<float>(ppc), q);

                    if (ctx.enable_profiling)
                    {
                        const uint64_t t3 = pico::perf::read_cpu_ticks();
                        ctx.profiler.add_ticks(pico::perf::Stage::Gather, t1 - t0);
                        ctx.profiler.add_ticks(pico::perf::Stage::Pusher, t2 - t1);
                        ctx.profiler.add_ticks(pico::perf::Stage::Deposit, t3 - t2);
                    }
                    if (ctx.enable_locality)
                    {
                        pico::diagnostics::LocalityProfiler<particle::ParticleBlock<BLOCK_SIZE>>::process_block(block, ctx.grid, thread_metrics);
                    }
                }
            }
        }
    }
};

struct GpuStagedPipeline
{
    template <std::size_t BLOCK_SIZE, typename GatherT, typename PusherT, typename ParticleBoundaryT, typename DepositT>
    static void execute(PipelineContext<BLOCK_SIZE>& ctx, GatherT& gather, PusherT& pusher, ParticleBoundaryT& particle_boundary, DepositT& deposit)
    {
        // clang-format off
        #if defined(__APPLE__)
        if constexpr (FullGpuParticlePipeline<GatherT, PusherT, DepositT, ParticleBoundaryT, BLOCK_SIZE>)
        {
            if (ctx.metal_particles != nullptr && ctx.metal_fields != nullptr)
            {
                for (auto& tc : ctx.thread_currents)
                {
                    tc.zero_out();
                }
                for (auto& tm : ctx.thread_metrics)
                {
                    tm.reset();
                }

                if (ctx.metal_particles->host_to_gpu_dirty)
                {
                    const uint64_t up_t0 = ctx.enable_profiling ? pico::perf::read_cpu_ticks() : 0;
                    ctx.metal_particles->upload_from_species(ctx.species, ctx.species_ppc, ctx.grid);
                    if (ctx.enable_profiling)
                    {
                        ctx.profiler.add_ticks(pico::perf::Stage::Boundaries, pico::perf::read_cpu_ticks() - up_t0);
                    }
                }

                if (ctx.metal_particles->active_count == 0)
                {
                    return;
                }

                const uint64_t fld_up_t0 = ctx.enable_profiling ? pico::perf::read_cpu_ticks() : 0;
                ctx.metal_fields->upload_fields_and_zero_current(ctx.fields, ctx.grid);
                if (ctx.enable_profiling)
                {
                    ctx.profiler.add_ticks(pico::perf::Stage::Boundaries, pico::perf::read_cpu_ticks() - fld_up_t0);
                }

                const float dt_f      = static_cast<float>(ctx.dt);
                auto&       metal_ctx = kernels::metal_backend::MetalContext::instance();
                auto*       queue     = metal_ctx.queue();

                if (!ctx.enable_profiling)
                {
                    // Fast path: single command buffer, zero profiling overhead
                    MTL::CommandBuffer*         command = queue->commandBuffer();
                    MTL::ComputeCommandEncoder* encoder = command->computeCommandEncoder();

                    gather.encode_gpu(encoder, *ctx.metal_particles, *ctx.metal_fields, ctx.grid);
                    pusher.encode_gpu(encoder, *ctx.metal_particles, dt_f);
                    deposit.encode_gpu(encoder, *ctx.metal_particles, *ctx.metal_fields, ctx.grid, dt_f);
                    particle_boundary.encode_gpu(encoder, *ctx.metal_particles, ctx.grid);

                    encoder->endEncoding();
                    command->commit();
                    command->waitUntilCompleted();

                    if (command->status() == MTL::CommandBufferStatusError)
                    {
                        throw std::runtime_error("Metal GPU command buffer execution failed.");
                    }
                }
                else
                {
                    // Profiled path: 4 back-to-back command buffers on the same serial queue
                    // so Metal records per-stage hardware GPUStartTime/GPUEndTime without mid-step stalls.
                    const uint64_t t_gpu_start = pico::perf::read_cpu_ticks();

                    MTL::CommandBuffer* cmd_gather = queue->commandBuffer();
                    {
                        MTL::ComputeCommandEncoder* enc = cmd_gather->computeCommandEncoder();
                        gather.encode_gpu(enc, *ctx.metal_particles, *ctx.metal_fields, ctx.grid);
                        enc->endEncoding();
                    }
                    cmd_gather->commit();

                    MTL::CommandBuffer* cmd_boris = queue->commandBuffer();
                    {
                        MTL::ComputeCommandEncoder* enc = cmd_boris->computeCommandEncoder();
                        pusher.encode_gpu(enc, *ctx.metal_particles, dt_f);
                        enc->endEncoding();
                    }
                    cmd_boris->commit();

                    MTL::CommandBuffer* cmd_deposit = queue->commandBuffer();
                    {
                        MTL::ComputeCommandEncoder* enc = cmd_deposit->computeCommandEncoder();
                        deposit.encode_gpu(enc, *ctx.metal_particles, *ctx.metal_fields, ctx.grid, dt_f);
                        enc->endEncoding();
                    }
                    cmd_deposit->commit();

                    MTL::CommandBuffer* cmd_boundary = queue->commandBuffer();
                    {
                        MTL::ComputeCommandEncoder* enc = cmd_boundary->computeCommandEncoder();
                        particle_boundary.encode_gpu(enc, *ctx.metal_particles, ctx.grid);
                        enc->endEncoding();
                    }
                    cmd_boundary->commit();

                    cmd_boundary->waitUntilCompleted();
                    const uint64_t t_gpu_end = pico::perf::read_cpu_ticks();

                    if (cmd_gather->status() == MTL::CommandBufferStatusError || cmd_boris->status() == MTL::CommandBufferStatusError ||
                        cmd_deposit->status() == MTL::CommandBufferStatusError || cmd_boundary->status() == MTL::CommandBufferStatusError)
                    {
                        throw std::runtime_error("Metal GPU command buffer execution failed.");
                    }

                    const uint64_t total_wall_ticks = t_gpu_end - t_gpu_start;
                    const double   sec_gather       = std::max(0.0, cmd_gather->GPUEndTime() - cmd_gather->GPUStartTime());
                    const double   sec_boris        = std::max(0.0, cmd_boris->GPUEndTime() - cmd_boris->GPUStartTime());
                    const double   sec_deposit      = std::max(0.0, cmd_deposit->GPUEndTime() - cmd_deposit->GPUStartTime());
                    const double   sec_boundary     = std::max(0.0, cmd_boundary->GPUEndTime() - cmd_boundary->GPUStartTime());
                    const double   sec_total        = sec_gather + sec_boris + sec_deposit + sec_boundary;

                    if (sec_total > 0.0)
                    {
                        const double scale = static_cast<double>(total_wall_ticks) / sec_total;
                        ctx.profiler.add_ticks(pico::perf::Stage::Gather, static_cast<uint64_t>(sec_gather * scale));
                        ctx.profiler.add_ticks(pico::perf::Stage::Pusher, static_cast<uint64_t>(sec_boris * scale));
                        ctx.profiler.add_ticks(pico::perf::Stage::Deposit, static_cast<uint64_t>(sec_deposit * scale));
                        ctx.profiler.add_ticks(pico::perf::Stage::Boundaries, static_cast<uint64_t>(sec_boundary * scale));
                    }
                    else
                    {
                        const uint64_t quarter = total_wall_ticks / 4;
                        ctx.profiler.add_ticks(pico::perf::Stage::Gather, quarter);
                        ctx.profiler.add_ticks(pico::perf::Stage::Pusher, quarter);
                        ctx.profiler.add_ticks(pico::perf::Stage::Deposit, quarter);
                        ctx.profiler.add_ticks(pico::perf::Stage::Boundaries, total_wall_ticks - 3 * quarter);
                    }
                }

                ctx.metal_particles->gpu_to_host_dirty = true;

                const uint64_t cur_dl_t0 = ctx.enable_profiling ? pico::perf::read_cpu_ticks() : 0;
                ctx.metal_fields->download_current(ctx.thread_currents[0]);
                if (ctx.enable_profiling)
                {
                    ctx.profiler.add_ticks(pico::perf::Stage::Boundaries, pico::perf::read_cpu_ticks() - cur_dl_t0);
                }

                if (ctx.enable_locality)
                {
                    const std::size_t   total_p    = ctx.metal_particles->active_count;
                    const std::size_t   num_chunks = (total_p + BLOCK_SIZE - 1) / BLOCK_SIZE;
                    const std::int32_t* cx_ptr     = ctx.metal_particles->cell_x.data();
                    const float*        lx_ptr     = ctx.metal_particles->local_x.data();
                    const double        dx         = ctx.grid.cell_size();

                    // clang-format off
                    #pragma omp parallel
                    // clang-format on
                    {
                        const int tid            = omp_get_thread_num();
                        auto&     thread_metrics = ctx.thread_metrics[tid];

                        particle::ParticleBlock<BLOCK_SIZE> temp_block{};

                        // clang-format off
                        #pragma omp for schedule(static) nowait
                        // clang-format on
                        for (std::size_t b = 0; b < num_chunks; ++b)
                        {
                            const std::size_t start = b * BLOCK_SIZE;
                            const std::size_t count = std::min(BLOCK_SIZE, total_p - start);
                            temp_block.activeCount  = count;

                            for (std::size_t i = 0; i < count; ++i)
                            {
                                temp_block.position_x[i] = (static_cast<double>(cx_ptr[start + i]) + static_cast<double>(lx_ptr[start + i])) * dx;
                            }

                            pico::diagnostics::LocalityProfiler<particle::ParticleBlock<BLOCK_SIZE>>::process_block(temp_block, ctx.grid, thread_metrics);
                        }
                    }
                }

                return;
            }
        }
#endif
        // clang-format on

        // Fallback for hybrid mode (e.g., CPU Gather/Deposit + GPU Boris)
        for (auto& tc : ctx.thread_currents)
        {
            tc.zero_out();
        }
        for (auto& tm : ctx.thread_metrics)
        {
            tm.reset();
        }

        const float dt_f = static_cast<float>(ctx.dt);

        // clang-format off
        #pragma omp parallel
        // clang-format on
        {
            const int tid            = omp_get_thread_num();
            auto&     thread_scratch = ctx.thread_scratch[tid];

            for (std::size_t s = 0; s < ctx.species.size(); ++s)
            {
                auto&       species  = ctx.species[s];
                const float q_over_m = species.base_charge() / species.base_mass();

                // clang-format off
                #pragma omp for schedule(static) nowait
                // clang-format on
                for (auto& block : species)
                {
                    const uint64_t t0 = ctx.enable_profiling ? pico::perf::read_cpu_ticks() : 0;
                    gather.gather_block(block, ctx.fields, ctx.grid, thread_scratch);

                    const uint64_t t1 = ctx.enable_profiling ? pico::perf::read_cpu_ticks() : 0;
                    pusher.push_block(block, thread_scratch, dt_f, q_over_m);

                    if (ctx.enable_profiling)
                    {
                        const uint64_t t2 = pico::perf::read_cpu_ticks();
                        ctx.profiler.add_ticks(pico::perf::Stage::Gather, t1 - t0);
                        ctx.profiler.add_ticks(pico::perf::Stage::Pusher, t2 - t1);
                    }
                }
            }
        }

        const uint64_t sync_t0 = ctx.enable_profiling ? pico::perf::read_cpu_ticks() : 0;
        pusher.sync();
        if (ctx.enable_profiling)
        {
            const uint64_t sync_t1 = pico::perf::read_cpu_ticks();
            ctx.profiler.add_ticks(pico::perf::Stage::Pusher, sync_t1 - sync_t0);
        }

        // clang-format off
        #pragma omp parallel
        // clang-format on
        {
            const int tid            = omp_get_thread_num();
            auto&     thread_current = ctx.thread_currents[tid];
            auto&     thread_metrics = ctx.thread_metrics[tid];

            for (std::size_t s = 0; s < ctx.species.size(); ++s)
            {
                auto&             species = ctx.species[s];
                const std::size_t ppc     = ctx.species_ppc[s];
                const float       q       = species.base_charge();

                // clang-format off
                #pragma omp for schedule(static) nowait
                // clang-format on
                for (auto& block : species)
                {
                    particle_boundary.apply(block, ctx.grid);

                    const uint64_t t0 = ctx.enable_profiling ? pico::perf::read_cpu_ticks() : 0;
                    deposit.deposit_block(block, thread_current, ctx.grid, dt_f, static_cast<float>(ppc), q);

                    if (ctx.enable_profiling)
                    {
                        const uint64_t t1 = pico::perf::read_cpu_ticks();
                        ctx.profiler.add_ticks(pico::perf::Stage::Deposit, t1 - t0);
                    }
                    if (ctx.enable_locality)
                    {
                        pico::diagnostics::LocalityProfiler<particle::ParticleBlock<BLOCK_SIZE>>::process_block(block, ctx.grid, thread_metrics);
                    }
                }
            }
        }
    }
};

} // namespace pico::pipeline