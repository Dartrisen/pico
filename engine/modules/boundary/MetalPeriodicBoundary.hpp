#pragma once

#include "data/grid/include/grid.hpp"
#include "data/particle/include/particle_block.hpp"

// clang-format off
#if defined(__APPLE__)
#include "data/metal/metal_storage.hpp"
#include "kernels/boundary/metal_boundary.hpp"
#include <Metal/Metal.hpp>
#endif
// clang-format on

#include <cmath>
#include <cstddef>

namespace pico::modules::boundary
{

template <std::size_t BLOCK_SIZE = 64>
struct MetalPeriodicBoundaryParticleHandler
{
    // clang-format off
    #if defined(__APPLE__)
    kernels::boundary::MetalParticleBoundary metal_boundary{};

    void encode_gpu(MTL::ComputeCommandEncoder* encoder, pico::metal_data::MetalParticleBuffer<BLOCK_SIZE>& particles, const Grid& grid) const
    {
        metal_boundary.encode(encoder, particles, grid, /*boundary_type=*/0u);
    }
    #endif
    // clang-format on

    void apply(particle::ParticleBlock<BLOCK_SIZE>& block, const Grid& grid) const noexcept
    {
        const float domain_length = static_cast<float>(grid.physical_size()) * static_cast<float>(grid.cell_size());

        for (std::size_t i = 0; i < block.activeCount; ++i)
        {
            // Wrap left boundary
            while (block.position_x[i] < 0.0f)
            {
                block.position_x[i] += domain_length;
            }

            // Wrap right boundary
            while (block.position_x[i] >= domain_length)
            {
                block.position_x[i] -= domain_length;
            }
        }
    }
};

} // namespace pico::modules::boundary