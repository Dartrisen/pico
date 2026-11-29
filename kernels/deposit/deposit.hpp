#pragma once

#include "data/field/include/field_system.hpp"
#include "data/grid/include/grid.hpp"
#include "data/particle/include/particle_block.hpp"

#include <cstddef>

namespace kernels::deposit
{

template <class Shape, std::size_t BLOCK_SIZE>
struct CurrentDeposit
{
    static void deposit(const particle::ParticleBlock<BLOCK_SIZE>& pb, FieldSystem<BLOCK_SIZE>& J, const Grid& grid, [[maybe_unused]] float dt, float ppc,
                        float base_charge) noexcept
    {
        constexpr int S = Shape::S;

        const double dx     = grid.cell_size();
        const double inv_dx = 1.0 / dx;

        const float base_scale = static_cast<float>((static_cast<double>(base_charge) / static_cast<double>(ppc)) * inv_dx);

        const int         guards  = static_cast<int>(grid.guard_cells());
        const std::size_t max_idx = J.num_blocks() * BLOCK_SIZE;

        for (std::size_t p = 0; p < pb.activeCount; ++p)
        {
            const double x         = static_cast<double>(pb.position_x[p]);
            const float  inv_gamma = pb.inv_gamma[p];
            const float  q_factor  = pb.weight[p] * base_scale;

            // Physical current flux: q * v = q * (u * inv_gamma)
            const float qvx = q_factor * (pb.momentum_x[p] * inv_gamma);
            const float qvy = q_factor * (pb.momentum_y[p] * inv_gamma);
            const float qvz = q_factor * (pb.momentum_z[p] * inv_gamma);

            const double x_norm = x * inv_dx;
            const auto   s_node = Shape::evaluate_normalized(x_norm);
            const auto   s_half = Shape::evaluate_normalized(x_norm - 0.5);

            for (int s = 0; s < S; ++s)
            {
                const int idx_half = s_half.i0 + guards + s;
                if (idx_half >= 0 && static_cast<std::size_t>(idx_half) < max_idx)
                {
                    J.field_x(static_cast<std::size_t>(idx_half)) += s_half.w[s] * qvx;
                }

                const int idx_node = s_node.i0 + guards + s;
                if (idx_node >= 0 && static_cast<std::size_t>(idx_node) < max_idx)
                {
                    const float w = s_node.w[s];
                    J.field_y(static_cast<std::size_t>(idx_node)) += w * qvy;
                    J.field_z(static_cast<std::size_t>(idx_node)) += w * qvz;
                }
            }
        }
    }
};

} // namespace kernels::deposit