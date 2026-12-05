#pragma once

#include "data/field/include/field_em.hpp"
#include "data/field/include/field_system.hpp"
#include "data/grid/include/grid.hpp"
#include "data/particle/include/particle_system.hpp"
#include "kernels/metal/metal_context.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pico::metal_data
{

#if defined(__APPLE__)
template <std::size_t BLOCK_SIZE>
struct MetalParticleBuffer
{
    using SharedFloat = kernels::metal_backend::SharedBuffer<float>;
    using SharedInt   = kernels::metal_backend::SharedBuffer<std::int32_t>;

    // Cell-relative coordinates for double-equivalent precision in 32-bit registers
    SharedInt   cell_x{};
    SharedFloat local_x{};
    SharedFloat dx_step{};

    // Specific momentum u = gamma * v and relativistic factor
    SharedFloat mom_x{};
    SharedFloat mom_y{};
    SharedFloat mom_z{};
    SharedFloat inv_gamma{};

    // Species & macroparticle attributes
    SharedFloat weight{};
    SharedFloat q_over_m{};
    SharedFloat charge_weight{}; // Precomputed (q * weight) / ppc

    // Device-resident FieldScratch (written by Gather, read by Boris)
    SharedFloat scratch_Ex{};
    SharedFloat scratch_Ey{};
    SharedFloat scratch_Ez{};
    SharedFloat scratch_Bx{};
    SharedFloat scratch_By{};
    SharedFloat scratch_Bz{};

    std::size_t active_count{0};
    bool        host_to_gpu_dirty{true};
    bool        gpu_to_host_dirty{false};

    void ensure_capacity(std::size_t total_particles)
    {
        cell_x.resize(total_particles);
        local_x.resize(total_particles);
        dx_step.resize(total_particles);
        mom_x.resize(total_particles);
        mom_y.resize(total_particles);
        mom_z.resize(total_particles);
        inv_gamma.resize(total_particles);
        weight.resize(total_particles);
        q_over_m.resize(total_particles);
        charge_weight.resize(total_particles);

        scratch_Ex.resize(total_particles);
        scratch_Ey.resize(total_particles);
        scratch_Ez.resize(total_particles);
        scratch_Bx.resize(total_particles);
        scratch_By.resize(total_particles);
        scratch_Bz.resize(total_particles);
    }

    void upload_from_species(const std::vector<particle::ParticleSystem<BLOCK_SIZE>>& species_list, const std::vector<std::size_t>& species_ppc, const Grid& grid)
    {
        std::size_t total = 0;
        for (const auto& sp : species_list)
        {
            total += sp.active_particles();
        }

        ensure_capacity(total);
        active_count = total;

        if (total == 0)
        {
            host_to_gpu_dirty = false;
            return;
        }

        const double       inv_dx    = 1.0 / grid.cell_size();
        const std::int32_t num_cells = static_cast<std::int32_t>(grid.physical_size());

        std::int32_t* cx_ptr = cell_x.data();
        float*        lx_ptr = local_x.data();
        float*        dx_ptr = dx_step.data();
        float*        mx_ptr = mom_x.data();
        float*        my_ptr = mom_y.data();
        float*        mz_ptr = mom_z.data();
        float*        ig_ptr = inv_gamma.data();
        float*        w_ptr  = weight.data();
        float*        qm_ptr = q_over_m.data();
        float*        qw_ptr = charge_weight.data();

        std::size_t offset = 0;
        for (std::size_t s = 0; s < species_list.size(); ++s)
        {
            const auto& sp       = species_list[s];
            const float q        = sp.base_charge();
            const float qm       = q / sp.base_mass();
            const float q_over_n = q / static_cast<float>(species_ppc[s]);

            for (const auto& block : sp)
            {
                const std::size_t count = block.activeCount;
                const std::size_t bytes = count * sizeof(float);

                for (std::size_t i = 0; i < count; ++i)
                {
                    const double xi   = block.position_x[i] * inv_dx;
                    const double fl   = std::floor(xi);
                    std::int32_t cell = static_cast<std::int32_t>(fl) % num_cells;
                    if (cell < 0)
                    {
                        cell += num_cells;
                    }

                    cx_ptr[offset + i] = cell;
                    lx_ptr[offset + i] = static_cast<float>(xi - fl);
                    dx_ptr[offset + i] = 0.0f;
                    qm_ptr[offset + i] = qm;
                    qw_ptr[offset + i] = q_over_n * block.weight[i];
                }

                std::memcpy(mx_ptr + offset, block.momentum_x.data(), bytes);
                std::memcpy(my_ptr + offset, block.momentum_y.data(), bytes);
                std::memcpy(mz_ptr + offset, block.momentum_z.data(), bytes);
                std::memcpy(ig_ptr + offset, block.inv_gamma.data(), bytes);
                std::memcpy(w_ptr + offset, block.weight.data(), bytes);

                offset += count;
            }
        }

        host_to_gpu_dirty = false;
        gpu_to_host_dirty = false;
    }

    void sync_to_species(std::vector<particle::ParticleSystem<BLOCK_SIZE>>& species_list, const Grid& grid)
    {
        if (!gpu_to_host_dirty || active_count == 0)
        {
            return;
        }

        const double        dx     = grid.cell_size();
        const std::int32_t* cx_ptr = cell_x.data();
        const float*        lx_ptr = local_x.data();
        const float*        mx_ptr = mom_x.data();
        const float*        my_ptr = mom_y.data();
        const float*        mz_ptr = mom_z.data();
        const float*        ig_ptr = inv_gamma.data();

        std::size_t offset = 0;
        for (auto& sp : species_list)
        {
            for (auto& block : sp)
            {
                const std::size_t count = block.activeCount;
                const std::size_t bytes = count * sizeof(float);

                for (std::size_t i = 0; i < count; ++i)
                {
                    block.position_x[i] = (static_cast<double>(cx_ptr[offset + i]) + static_cast<double>(lx_ptr[offset + i])) * dx;
                }

                std::memcpy(block.momentum_x.data(), mx_ptr + offset, bytes);
                std::memcpy(block.momentum_y.data(), my_ptr + offset, bytes);
                std::memcpy(block.momentum_z.data(), mz_ptr + offset, bytes);
                std::memcpy(block.inv_gamma.data(), ig_ptr + offset, bytes);

                offset += count;
            }
        }

        gpu_to_host_dirty = false;
    }
};

template <std::size_t BLOCK_SIZE>
struct MetalFieldBuffer
{
    using SharedFloat = kernels::metal_backend::SharedBuffer<float>;

    SharedFloat Ex{};
    SharedFloat Ey{};
    SharedFloat Ez{};
    SharedFloat Bx{};
    SharedFloat By{};
    SharedFloat Bz{};

    SharedFloat Jx{};
    SharedFloat Jy{};
    SharedFloat Jz{};

    std::size_t total_cells{0};

    void ensure_capacity(const Grid& grid)
    {
        const std::size_t n_total = grid.physical_size() + 2 * grid.guard_cells();
        total_cells               = n_total;

        Ex.resize(n_total);
        Ey.resize(n_total);
        Ez.resize(n_total);
        Bx.resize(n_total);
        By.resize(n_total);
        Bz.resize(n_total);

        Jx.resize(n_total);
        Jy.resize(n_total);
        Jz.resize(n_total);
    }

    void upload_fields_and_zero_current(const EMFields<BLOCK_SIZE>& fields, const Grid& grid)
    {
        ensure_capacity(grid);

        float* ex_dst = Ex.data();
        float* ey_dst = Ey.data();
        float* ez_dst = Ez.data();
        float* bx_dst = Bx.data();
        float* by_dst = By.data();
        float* bz_dst = Bz.data();

        for (std::size_t idx = 0; idx < total_cells; ++idx)
        {
            ex_dst[idx] = fields.E.field_x(idx);
            ey_dst[idx] = fields.E.field_y(idx);
            ez_dst[idx] = fields.E.field_z(idx);
            bx_dst[idx] = fields.B.field_x(idx);
            by_dst[idx] = fields.B.field_y(idx);
            bz_dst[idx] = fields.B.field_z(idx);
        }

        Jx.zero_out();
        Jy.zero_out();
        Jz.zero_out();
    }

    void download_current(FieldSystem<BLOCK_SIZE>& current) const
    {
        const float* jx_src = Jx.data();
        const float* jy_src = Jy.data();
        const float* jz_src = Jz.data();

        for (std::size_t idx = 0; idx < total_cells; ++idx)
        {
            current.field_x(idx) = jx_src[idx];
            current.field_y(idx) = jy_src[idx];
            current.field_z(idx) = jz_src[idx];
        }
    }
};
#endif

} // namespace pico::metal_data