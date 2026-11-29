#include <metal_stdlib>
using namespace metal;

kernel void relativistic_boris_push(
    device float*       dx_out         [[buffer(0)]],
    device float*       mom_x          [[buffer(1)]],
    device float*       mom_y          [[buffer(2)]],
    device float*       mom_z          [[buffer(3)]],
    device float*       inv_gamma_out  [[buffer(4)]],
    device const float* q_over_m       [[buffer(5)]],
    device const float* Ex             [[buffer(6)]],
    device const float* Ey             [[buffer(7)]],
    device const float* Ez             [[buffer(8)]],
    device const float* Bx             [[buffer(9)]],
    device const float* By             [[buffer(10)]],
    device const float* Bz             [[buffer(11)]],
    constant float&     dt             [[buffer(12)]],
    constant uint&      active_count   [[buffer(13)]],
    uint                p              [[thread_position_in_grid]])
{
    if (p >= active_count)
        return;

    const float half_qm_dt = 0.5f * q_over_m[p] * dt;

    // --- Half electric acceleration (specific momentum u = gamma * v) ---
    float ux = mom_x[p] + half_qm_dt * Ex[p];
    float uy = mom_y[p] + half_qm_dt * Ey[p];
    float uz = mom_z[p] + half_qm_dt * Ez[p];

    // --- Magnetic rotation vector t = (q / 2m) * dt * B / gamma^- ---
    const float u_sq    = ux * ux + uy * uy + uz * uz;
    const float t_scale = half_qm_dt * rsqrt(1.0f + u_sq);

    const float tx = t_scale * Bx[p];
    const float ty = t_scale * By[p];
    const float tz = t_scale * Bz[p];

    const float t2      = tx * tx + ty * ty + tz * tz;
    const float s_scale = 2.0f / (1.0f + t2);
    const float sx      = s_scale * tx;
    const float sy      = s_scale * ty;
    const float sz      = s_scale * tz;

    // --- Boris rotation ---
    const float uxp = ux + (uy * tz - uz * ty);
    const float uyp = uy + (uz * tx - ux * tz);
    const float uzp = uz + (ux * ty - uy * tx);

    ux += (uyp * sz - uzp * sy);
    uy += (uzp * sx - uxp * sz);
    uz += (uxp * sy - uyp * sx);

    // --- Second half electric acceleration ---
    ux += half_qm_dt * Ex[p];
    uy += half_qm_dt * Ey[p];
    uz += half_qm_dt * Ez[p];

    const float u_final_sq = ux * ux + uy * uy + uz * uz;
    const float inv_gamma  = rsqrt(1.0f + u_final_sq);

    mom_x[p]         = ux;
    mom_y[p]         = uy;
    mom_z[p]         = uz;
    inv_gamma_out[p] = inv_gamma;
    dx_out[p]        = dt * ux * inv_gamma;
}