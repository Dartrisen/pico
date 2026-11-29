#pragma once

#include "data/field/include/field_em.hpp"
#include "data/particle/include/particle_block.hpp"

#include <algorithm>
#include <cstddef>

namespace kernels::gather
{

template <class Shape, std::size_t BLOCK_SIZE>
struct FieldGather
{
    static void gather(const particle::ParticleBlock<BLOCK_SIZE>& pb, const EMFields<BLOCK_SIZE>& fields, const Grid& grid, FieldScratch<BLOCK_SIZE>& scratch) noexcept
    {
        constexpr int S = Shape::S;

        const double dx     = grid.cell_size();
        const double inv_dx = 1.0 / dx;

        const int guards = static_cast<int>(grid.guard_cells());

        const double max_x = (static_cast<double>(grid.physical_size()) - 1e-7) * dx;

        for (std::size_t p = 0; p < pb.activeCount; ++p)
        {
            const double x = std::clamp(static_cast<double>(pb.position_x[p]), 0.0, max_x);

            const double x_norm = x * inv_dx;

            const auto node = Shape::evaluate_normalized(x_norm);

            const auto half = Shape::evaluate_normalized(x_norm - 0.5);

            const int node_start = node.i0 + guards;
            const int half_start = half.i0 + guards;

            float ex = 0.0f;
            float ey = 0.0f;
            float ez = 0.0f;

            float bx = 0.0f;
            float by = 0.0f;
            float bz = 0.0f;

            for (int s = 0; s < S; ++s)
            {
                const int h = half_start + s;
                const int n = node_start + s;

                const float wh = half.w[s];
                const float wn = node.w[s];

                ex += wh * fields.E.field_x(h);
                by += wh * fields.B.field_y(h);
                bz += wh * fields.B.field_z(h);

                ey += wn * fields.E.field_y(n);
                ez += wn * fields.E.field_z(n);
                bx += wn * fields.B.field_x(n);
            }

            scratch.Ex[p] = ex;
            scratch.Ey[p] = ey;
            scratch.Ez[p] = ez;

            scratch.Bx[p] = bx;
            scratch.By[p] = by;
            scratch.Bz[p] = bz;
        }
    }
};

} // namespace kernels::gather