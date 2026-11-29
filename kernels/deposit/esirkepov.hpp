#pragma once

#include "data/field/include/field_system.hpp"
#include "data/grid/include/grid.hpp"
#include "data/particle/include/particle_block.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace kernels::deposit
{

template <class Shape, std::size_t BLOCK_SIZE>
struct EsirkepovDeposit
{
    static void deposit(const particle::ParticleBlock<BLOCK_SIZE>& pb, FieldSystem<BLOCK_SIZE>& J, const Grid& grid, float dt, float ppc, float base_charge) noexcept
    {
        constexpr int S = Shape::S;

        const double dx     = grid.cell_size();
        const double inv_dx = 1.0 / dx;

        const double inv_dt = 1.0 / static_cast<double>(dt);

        const double charge_scale = 1.0 / static_cast<double>(ppc);

        const int guards = static_cast<int>(grid.guard_cells());

        const std::size_t max_idx = J.num_blocks() * BLOCK_SIZE;

        for (std::size_t p = 0; p < pb.activeCount; ++p)
        {
            const float q = pb.weight[p] * base_charge;

            const double ux        = static_cast<double>(pb.momentum_x[p]);
            const double uy        = static_cast<double>(pb.momentum_y[p]);
            const double uz        = static_cast<double>(pb.momentum_z[p]);
            const double inv_gamma = static_cast<double>(pb.inv_gamma[p]);

            const double vx = ux * inv_gamma;
            const double vy = uy * inv_gamma;
            const double vz = uz * inv_gamma;

            const double x2 = static_cast<double>(pb.position_x[p]);

            const double x1 = x2 - vx * static_cast<double>(dt);

            // Shape functions at old/new particle positions.
            const auto s1 = Shape::evaluate_normalized(x1 * inv_dx);
            const auto s2 = Shape::evaluate_normalized(x2 * inv_dx);

            const int i0_1 = s1.i0;
            const int i0_2 = s2.i0;

            /*
             * Longitudinal current.
             *
             * The cumulative difference of the old/new
             * shape functions gives the charge flux.
             */
            const int min_node = std::min(i0_1, i0_2);
            const int max_node = std::max(i0_1 + S, i0_2 + S);

            const float q_jscale = q * static_cast<float>(charge_scale * inv_dt);

            float accumulated_flux = 0.0f;

            for (int node = min_node; node < max_node - 1; ++node)
            {
                float w1 = 0.0f;
                float w2 = 0.0f;

                if (node >= i0_1 && node < i0_1 + S)
                {
                    w1 = s1.w[node - i0_1];
                }

                if (node >= i0_2 && node < i0_2 + S)
                {
                    w2 = s2.w[node - i0_2];
                }

                accumulated_flux -= w2 - w1;

                const int idx = node + guards;

                if (idx >= 0 && static_cast<std::size_t>(idx) < max_idx)
                {
                    J.field_x(static_cast<std::size_t>(idx)) += accumulated_flux * q_jscale;
                }
            }

            /*
             * Transverse current.
             *
             * NOTE:
             * This is existing transverse deposition (1D) and is *not* the complete Esirkepov transverse formulation.
             */
            const float q_factor = q * static_cast<float>(charge_scale * inv_dx);
            const float qvy      = q_factor * static_cast<float>(vy);
            const float qvz      = q_factor * static_cast<float>(vz);

            for (int s = 0; s < S; ++s)
            {
                const float w1 = s1.w[s];
                const float w2 = s2.w[s];

                const int n1 = i0_1 + guards + s;

                if (n1 >= 0 && static_cast<std::size_t>(n1) < max_idx)
                {
                    J.field_y(static_cast<std::size_t>(n1)) += 0.5f * w1 * qvy;
                    J.field_z(static_cast<std::size_t>(n1)) += 0.5f * w1 * qvz;
                }

                const int n2 = i0_2 + guards + s;

                if (n2 >= 0 && static_cast<std::size_t>(n2) < max_idx)
                {
                    J.field_y(static_cast<std::size_t>(n2)) += 0.5f * w2 * qvy;
                    J.field_z(static_cast<std::size_t>(n2)) += 0.5f * w2 * qvz;
                }
            }
        }
    }
};

} // namespace kernels::deposit