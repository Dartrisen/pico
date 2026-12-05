#include <metal_stdlib>
using namespace metal;

struct BoundaryParams
{
    uint  active_count;
    int   physical_cells;
    float inv_dx;
    uint  boundary_type; // 0 = Periodic, 1 = Reflecting
};

kernel void advance_and_wrap_particles(
    device int*              cell_x   [[buffer(0)]],
    device float*            local_x  [[buffer(1)]],
    device const float*      dx_step  [[buffer(2)]],
    device float*            mom_x    [[buffer(3)]],
    constant BoundaryParams& params   [[buffer(4)]],
    uint                     p        [[thread_position_in_grid]])
{
    if (p >= params.active_count)
    {
        return;
    }

    const float x_rel = local_x[p] + dx_step[p] * params.inv_dx;
    const int   shift = int(floor(x_rel));
    float       frac  = x_rel - float(shift);
    int         cell  = cell_x[p] + shift;

    if (params.boundary_type == 0u)
    {
        cell %= params.physical_cells;
        if (cell < 0)
        {
            cell += params.physical_cells;
        }
    }
    else
    {
        if (cell < 0)
        {
            cell     = 0;
            frac     = 1.0f - frac;
            mom_x[p] = -mom_x[p];
        }
        else if (cell >= params.physical_cells)
        {
            cell     = params.physical_cells - 1;
            frac     = 1.0f - frac;
            mom_x[p] = -mom_x[p];
        }
    }

    cell_x[p]  = cell;
    local_x[p] = frac;
}