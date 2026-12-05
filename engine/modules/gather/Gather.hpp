#pragma once

#include "data/field/include/field_em.hpp"
#include "data/grid/include/grid.hpp"
#include "data/particle/include/particle_block.hpp"
#include "kernels/gather/gather.hpp"

// clang-format off
#if defined(__APPLE__)
#include "data/metal/metal_storage.hpp"
#include "kernels/gather/metal_gather.hpp"
#include <Metal/Metal.hpp>
#endif
// clang-format on

#include <cstddef>

namespace pico::modules::gather
{

template <class Shape, std::size_t BLOCK_SIZE>
struct Gather
{
    void gather_block(const particle::ParticleBlock<BLOCK_SIZE>& block, const EMFields<BLOCK_SIZE>& fields, const Grid& grid, FieldScratch<BLOCK_SIZE>& scratch) const
    {
        kernels::gather::FieldGather<Shape, BLOCK_SIZE>::gather(block, fields, grid, scratch);
    }
};

template <class Shape, std::size_t BLOCK_SIZE>
struct MetalGather
{
    // clang-format off
    #if defined(__APPLE__)
    kernels::gather::MetalCubicGather metal_gather{};

    void encode_gpu(MTL::ComputeCommandEncoder* encoder, const pico::metal_data::MetalParticleBuffer<BLOCK_SIZE>& particles,
                    const pico::metal_data::MetalFieldBuffer<BLOCK_SIZE>& fields, const Grid& grid) const
    {
        metal_gather.encode(encoder, particles, fields, grid);
    }
    #endif
    // clang-format on

    void gather_block(const particle::ParticleBlock<BLOCK_SIZE>& block, const EMFields<BLOCK_SIZE>& fields, const Grid& grid, FieldScratch<BLOCK_SIZE>& scratch) const
    {
        kernels::gather::FieldGather<Shape, BLOCK_SIZE>::gather(block, fields, grid, scratch);
    }
};

// clang-format off
#if defined(__APPLE__)
template <class Shape, std::size_t BLOCK_SIZE>
using DefaultGather = MetalGather<Shape, BLOCK_SIZE>;
#else
template <class Shape, std::size_t BLOCK_SIZE>
using DefaultGather = Gather<Shape, BLOCK_SIZE>;
#endif
// clang-format on

} // namespace pico::modules::gather