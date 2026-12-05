#include <metal_stdlib>
using namespace metal;

struct GatherParams
{
    uint active_count;
    int  guard_cells;
    int  physical_cells;
};

inline float4 cubic_bspline_weights(float u)
{
    const float om = 1.0f - u;
    const float u2 = u * u;
    const float u3 = u2 * u;

    return float4(
        (om * om * om) * (1.0f / 6.0f),
        (3.0f * u3 - 6.0f * u2 + 4.0f) * (1.0f / 6.0f),
        (-3.0f * u3 + 3.0f * u2 + 3.0f * u + 1.0f) * (1.0f / 6.0f),
        u3 * (1.0f / 6.0f));
}

inline float sample_cubic(device const float* field, int center_idx, float4 w)
{
    return w.x * field[center_idx - 1]
         + w.y * field[center_idx]
         + w.z * field[center_idx + 1]
         + w.w * field[center_idx + 2];
}

kernel void gather_fields_cubic(
    device const int*    cell_x   [[buffer(0)]],
    device const float*  local_x  [[buffer(1)]],
    device const float*  Ex_grid  [[buffer(2)]],
    device const float*  Ey_grid  [[buffer(3)]],
    device const float*  Ez_grid  [[buffer(4)]],
    device const float*  Bx_grid  [[buffer(5)]],
    device const float*  By_grid  [[buffer(6)]],
    device const float*  Bz_grid  [[buffer(7)]],
    device float*        Ex_out   [[buffer(8)]],
    device float*        Ey_out   [[buffer(9)]],
    device float*        Ez_out   [[buffer(10)]],
    device float*        Bx_out   [[buffer(11)]],
    device float*        By_out   [[buffer(12)]],
    device float*        Bz_out   [[buffer(13)]],
    constant GatherParams& params [[buffer(14)]],
    uint                 p        [[thread_position_in_grid]])
{
    if (p >= params.active_count)
    {
        return;
    }

    const int   c = cell_x[p];
    const float u = local_x[p];

    // Integer-node Yee grid (x_i = i * dx): Ey, Ez, Bx
    const int    i_node = c + params.guard_cells;
    const float4 w_node = cubic_bspline_weights(u);

    Ey_out[p] = sample_cubic(Ey_grid, i_node, w_node);
    Ez_out[p] = sample_cubic(Ez_grid, i_node, w_node);
    Bx_out[p] = sample_cubic(Bx_grid, i_node, w_node);

    // Half-cell Yee grid (x_{i+1/2} = (i + 0.5) * dx): Ex, By, Bz
    const bool   ge_half = (u >= 0.5f);
    const int    i_half  = i_node - (ge_half ? 0 : 1);
    const float  u_half  = u + (ge_half ? -0.5f : 0.5f);
    const float4 w_half  = cubic_bspline_weights(u_half);

    Ex_out[p] = sample_cubic(Ex_grid, i_half, w_half);
    By_out[p] = sample_cubic(By_grid, i_half, w_half);
    Bz_out[p] = sample_cubic(Bz_grid, i_half, w_half);
}