#pragma once

#include "data/grid/include/grid.hpp"
#include "kernels/deposit/deposit.hpp"
#include "kernels/deposit/esirkepov.hpp"

// clang-format off
#if defined(__APPLE__)
#include "data/metal/metal_storage.hpp"
#include "kernels/deposit/metal_deposit.hpp"
#include <Metal/Metal.hpp>
#endif
// clang-format on

#include <cstddef>
#include <cstdint>

namespace pico::modules::deposit
{

template <class Shape, std::size_t BLOCK_SIZE>
struct SimpleDeposit
{
    template <typename Block, typename FieldSystem, typename GridT>
    void deposit_block(const Block& block, FieldSystem& current, const GridT& grid, double dt, uint32_t n_ppc, float base_charge) const
    {
        kernels::deposit::CurrentDeposit<Shape, BLOCK_SIZE>::deposit(block, current, grid, dt, n_ppc, base_charge);
    }
};

template <class Shape, std::size_t BLOCK_SIZE>
struct EsirkepovDeposit
{
    template <typename Block, typename FieldSystem, typename GridT>
    void deposit_block(const Block& block, FieldSystem& current, const GridT& grid, double dt, uint32_t n_ppc, float base_charge) const
    {
        kernels::deposit::EsirkepovDeposit<Shape, BLOCK_SIZE>::deposit(block, current, grid, dt, n_ppc, base_charge);
    }
};

template <class Shape, std::size_t BLOCK_SIZE>
struct MetalEsirkepovDeposit
{
    // clang-format off
    #if defined(__APPLE__)
    kernels::deposit::MetalCubicEsirkepovDeposit metal_deposit{};

    void encode_gpu(MTL::ComputeCommandEncoder* encoder, const pico::metal_data::MetalParticleBuffer<BLOCK_SIZE>& particles,
                    pico::metal_data::MetalFieldBuffer<BLOCK_SIZE>& fields, const Grid& grid, float dt) const
    {
        metal_deposit.encode(encoder, particles, fields, grid, dt);
    }
    #endif
    // clang-format on

    template <typename Block, typename FieldSystem, typename GridT>
    void deposit_block(const Block& block, FieldSystem& current, const GridT& grid, double dt, uint32_t n_ppc, float base_charge) const
    {
        kernels::deposit::EsirkepovDeposit<Shape, BLOCK_SIZE>::deposit(block, current, grid, dt, n_ppc, base_charge);
    }
};

// clang-format off
#if defined(__APPLE__)
template <class Shape, std::size_t BLOCK_SIZE>
using DefaultEsirkepovDeposit = MetalEsirkepovDeposit<Shape, BLOCK_SIZE>;
#else
template <class Shape, std::size_t BLOCK_SIZE>
using DefaultEsirkepovDeposit = EsirkepovDeposit<Shape, BLOCK_SIZE>;
#endif
// clang-format on

} // namespace pico::modules::deposit