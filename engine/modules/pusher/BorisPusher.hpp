#pragma once

#include "data/field/include/field_em.hpp"
#include "data/particle/include/particle_system.hpp"
#include "kernels/pusher/boris.hpp"
#include "kernels/pusher/relativistic_boris.hpp"

// clang-format off
#if defined(__APPLE__)
#include "kernels/pusher/metal_boris.hpp"
#endif
// clang-format on

#include <cstddef>

namespace pico::modules::pusher
{

enum class ExecutionMode
{
    CPU_Standard,
    CPU_Relativistic,
    GPU_Metal
};

// Standard CPU OpenMP Boris Pusher
template <std::size_t BLOCK_SIZE>
struct BorisPusher
{
    void push_block(particle::ParticleBlock<BLOCK_SIZE>& block, const FieldScratch<BLOCK_SIZE>& fields, double dt, float q_over_m) const
    {
        kernels::pusher::BorisPusher<BLOCK_SIZE>::push_block(block, fields, dt, q_over_m);
    }
};

// Relativistic CPU OpenMP Boris Pusher
template <std::size_t BLOCK_SIZE>
struct RelativisticBorisPusher
{
    void push_block(particle::ParticleBlock<BLOCK_SIZE>& block, const FieldScratch<BLOCK_SIZE>& fields, double dt, float q_over_m) const
    {
        kernels::pusher::RelativisticBorisPusher<BLOCK_SIZE>::push_block(block, fields, dt, q_over_m);
    }
};

// Dedicated GPU Metal Boris Pusher (falls back to RelativisticBorisPusher on non-Apple platforms)
template <std::size_t BLOCK_SIZE>
struct MetalBorisPusher
{
    // clang-format off
    #if defined(__APPLE__)
    kernels::pusher::MetalRelativisticBorisPusher<BLOCK_SIZE> metal_pusher{};

    void encode_gpu(MTL::ComputeCommandEncoder* encoder, pico::metal_data::MetalParticleBuffer<BLOCK_SIZE>& particles, float dt) const
    {
        metal_pusher.encode(encoder, particles, dt);
    }
    #endif
    // clang-format on

    void push_block(particle::ParticleBlock<BLOCK_SIZE>& block, const FieldScratch<BLOCK_SIZE>& fields, float dt, float q_over_m) const
    {
        // clang-format off
        #if defined(__APPLE__)
        metal_pusher.push_block(block, fields, dt, q_over_m);
        #else
        kernels::pusher::RelativisticBorisPusher<BLOCK_SIZE>::push_block(block, fields, static_cast<double>(dt), q_over_m);
        #endif
        // clang-format on
    }

    void sync() const
    {
        // clang-format off
        #if defined(__APPLE__)
        metal_pusher.sync();
        #endif
        // clang-format on
    }
};

// Hot-Switchable Unified Engine Pusher
template <std::size_t BLOCK_SIZE>
struct HotSwitchBorisPusher
{
    ExecutionMode mode = ExecutionMode::CPU_Relativistic;

    // clang-format off
    #if defined(__APPLE__)
    kernels::pusher::MetalRelativisticBorisPusher<BLOCK_SIZE> metal_pusher{};
    #endif
    // clang-format on

    void set_mode(ExecutionMode new_mode) noexcept
    {
        mode = new_mode;
    }

    void push_block(particle::ParticleBlock<BLOCK_SIZE>& block, const FieldScratch<BLOCK_SIZE>& fields, float dt, float q_over_m) const
    {
        switch (mode)
        {
            case ExecutionMode::GPU_Metal:
                // clang-format off
                #if defined(__APPLE__)
                metal_pusher.push_block(block, fields, dt, q_over_m);
                break;
                #else
                [[fallthrough]];
                #endif
                // clang-format on
            case ExecutionMode::CPU_Relativistic:
                kernels::pusher::RelativisticBorisPusher<BLOCK_SIZE>::push_block(block, fields, static_cast<double>(dt), q_over_m);
                break;

            case ExecutionMode::CPU_Standard:
            default:
                kernels::pusher::BorisPusher<BLOCK_SIZE>::push_block(block, fields, static_cast<double>(dt), q_over_m);
                break;
        }
    }

    void sync() const
    {
        // clang-format off
        #if defined(__APPLE__)
        metal_pusher.sync();
        #endif
        // clang-format on
    }
};

// Platform-default relativistic pusher (automatically selects Metal on macOS, OpenMP CPU elsewhere)
// clang-format off
#if defined(__APPLE__)
template <std::size_t BLOCK_SIZE>
using DefaultRelativisticPusher = MetalBorisPusher<BLOCK_SIZE>;
#else
template <std::size_t BLOCK_SIZE>
using DefaultRelativisticPusher = RelativisticBorisPusher<BLOCK_SIZE>;
#endif
// clang-format on

} // namespace pico::modules::pusher