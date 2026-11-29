#pragma once

#include "data/field/include/field_em.hpp"
#include "data/field/include/field_system.hpp"
#include "data/particle/include/particle_system.hpp"
#include "engine/perf/LocalityProfiler.hpp"
#include "engine/perf/PipelineProfiler.hpp"

#include <cstddef>
#include <cstdint>
#include <omp.h>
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
};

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
                    if constexpr (requires { pusher.push_block(block, thread_scratch, dt_f, q_over_m); })
                    {
                        pusher.push_block(block, thread_scratch, dt_f, q_over_m);
                    }
                    else
                    {
                        pusher.push_block(block, thread_scratch, ctx.dt);
                    }

                    particle_boundary.apply(block, ctx.grid);

                    const uint64_t t2 = ctx.enable_profiling ? pico::perf::read_cpu_ticks() : 0;
                    if constexpr (requires { deposit.deposit_block(block, thread_current, ctx.grid, dt_f, static_cast<float>(ppc), q); })
                    {
                        deposit.deposit_block(block, thread_current, ctx.grid, dt_f, static_cast<float>(ppc), q);
                    }
                    else
                    {
                        deposit.deposit_block(block, thread_current, ctx.grid, ctx.dt, ppc);
                    }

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
        for (auto& tc : ctx.thread_currents)
            tc.zero_out();
        for (auto& tm : ctx.thread_metrics)
            tm.reset();

        const float dt_f = static_cast<float>(ctx.dt);

        // Stage 1: Parallel Field Gather & Async GPU Command Encoding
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
                    if constexpr (requires { pusher.push_block(block, thread_scratch, dt_f, q_over_m); })
                    {
                        pusher.push_block(block, thread_scratch, dt_f, q_over_m);
                    }
                    else
                    {
                        pusher.push_block(block, thread_scratch, ctx.dt);
                    }

                    if (ctx.enable_profiling)
                    {
                        const uint64_t t2 = pico::perf::read_cpu_ticks();
                        ctx.profiler.add_ticks(pico::perf::Stage::Gather, t1 - t0);
                        ctx.profiler.add_ticks(pico::perf::Stage::Pusher, t2 - t1); // Command encoding duration
                    }
                }
            }
        }

        // Stage 2: Hardware Sync & Background Callback Execution
        const uint64_t sync_t0 = ctx.enable_profiling ? pico::perf::read_cpu_ticks() : 0;
        pusher.sync();
        if (ctx.enable_profiling)
        {
            const uint64_t sync_t1 = pico::perf::read_cpu_ticks();
            ctx.profiler.add_ticks(pico::perf::Stage::Pusher, sync_t1 - sync_t0); // GPU hardware wait duration
        }

        // Stage 3: Post-Sync Particle Boundaries & Current Deposition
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
                    if constexpr (requires { deposit.deposit_block(block, thread_current, ctx.grid, dt_f, static_cast<float>(ppc), q); })
                    {
                        deposit.deposit_block(block, thread_current, ctx.grid, dt_f, static_cast<float>(ppc), q);
                    }
                    else
                    {
                        deposit.deposit_block(block, thread_current, ctx.grid, ctx.dt, ppc);
                    }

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