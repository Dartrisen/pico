#pragma once
#include "data/field/include/field_em.hpp"
#include "kernels/field/maxwell_yee.hpp"

namespace pico::modules::field
{

template <size_t BLOCK_SIZE>
struct YeeMaxwell
{
    template <typename FieldBoundaryT>
    inline void solve(EMFields<BLOCK_SIZE>& fields, const FieldSystem<BLOCK_SIZE>& J, FieldBoundaryT& boundary, float dt)
    {
        const Grid& grid = fields.E.grid();

        // 1. Half-step B: t^n -> t^(n+1/2)
        kernels::field::YeeMaxwell<BLOCK_SIZE>::advance_magnetic_field(fields.B, fields.E, grid, 0.5f * dt);

        // 2. Sync B guards (advance_electric_field reads B[G-1] at i = G)
        boundary.fill_field_guards(fields, grid);

        // 3. Full-step E: t^n -> t^(n+1) using centered B^(n+1/2) and full dt
        kernels::field::YeeMaxwell<BLOCK_SIZE>::advance_electric_field(fields.E, fields.B, J, grid, dt);

        // 4. Sync E guards (advance_magnetic_field reads E[G+N] at i = G+N-1)
        boundary.fill_field_guards(fields, grid);

        // 5. Half-step B: t^(n+1/2) -> t^(n+1)
        kernels::field::YeeMaxwell<BLOCK_SIZE>::advance_magnetic_field(fields.B, fields.E, grid, 0.5f * dt);
    }
};

} // namespace pico::modules::field