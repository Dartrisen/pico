#include <metal_stdlib>
using namespace metal;

struct DepositParams
{
    uint  active_count;
    int   guard_cells;
    int   physical_cells;
    float dx;
    float inv_dx;
    float inv_dt;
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

inline void atomic_add_f32(device float* addr, float val)
{
#if __METAL_VERSION__ >= 300
    atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(addr), val, memory_order_relaxed);
#else
    device atomic_uint* uaddr = reinterpret_cast<device atomic_uint*>(addr);
    uint                old_u = atomic_load_explicit(uaddr, memory_order_relaxed);
    uint                new_u;
    do
    {
        new_u = as_type<uint>(as_type<float>(old_u) + val);
    } while (!atomic_compare_exchange_weak_explicit(uaddr, &old_u, new_u, memory_order_relaxed, memory_order_relaxed));
#endif
}

kernel void esirkepov_deposit_cubic(
    device const int*      cell_x        [[buffer(0)]],
    device const float*    local_x       [[buffer(1)]],
    device const float*    dx_step       [[buffer(2)]],
    device const float*    mom_y         [[buffer(3)]],
    device const float*    mom_z         [[buffer(4)]],
    device const float*    inv_gamma     [[buffer(5)]],
    device const float*    charge_weight [[buffer(6)]],
    device float*          Jx_grid       [[buffer(7)]],
    device float*          Jy_grid       [[buffer(8)]],
    device float*          Jz_grid       [[buffer(9)]],
    constant DepositParams& params       [[buffer(10)]],
    uint                   p             [[thread_position_in_grid]])
{
    if (p >= params.active_count)
    {
        return;
    }

    const int   i1 = cell_x[p] + params.guard_cells;
    const float u1 = local_x[p];

    const float x2_rel = u1 + dx_step[p] * params.inv_dx;
    const int   shift  = int(floor(x2_rel));
    const float u2     = x2_rel - float(shift);
    const int   i2     = i1 + shift;

    const int base_idx = min(i1, i2) - 1;
    const int off1     = (i1 - 1) - base_idx;
    const int off2     = (i2 - 1) - base_idx;

    const float4 w1 = cubic_bspline_weights(u1);
    const float4 w2 = cubic_bspline_weights(u2);

    float S1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float S2[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    S1[off1 + 0] = w1.x;
    S1[off1 + 1] = w1.y;
    S1[off1 + 2] = w1.z;
    S1[off1 + 3] = w1.w;

    S2[off2 + 0] = w2.x;
    S2[off2 + 1] = w2.y;
    S2[off2 + 2] = w2.z;
    S2[off2 + 3] = w2.w;

    const float qw     = charge_weight[p];
    const float ig     = inv_gamma[p];
    const float jx_fac = qw * params.dx * params.inv_dt;
    const float jy_fac = qw * mom_y[p] * ig;
    const float jz_fac = qw * mom_z[p] * ig;

    float flux = 0.0f;
    for (int k = 0; k < 6; ++k)
    {
        const int idx = base_idx + k;
        flux += (S1[k] - S2[k]);

        // Longitudinal current J_x at half-cell idx + 1/2
        if (k < 5 && flux != 0.0f)
        {
            atomic_add_f32(&Jx_grid[idx], jx_fac * flux);
        }

        // Transverse currents J_y, J_z at integer node idx
        const float s_avg = 0.5f * (S1[k] + S2[k]);
        if (s_avg != 0.0f)
        {
            atomic_add_f32(&Jy_grid[idx], jy_fac * s_avg);
            atomic_add_f32(&Jz_grid[idx], jz_fac * s_avg);
        }
    }
}