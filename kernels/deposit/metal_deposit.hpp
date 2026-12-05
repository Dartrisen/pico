#pragma once

#include "data/grid/include/grid.hpp"
#include "data/metal/metal_storage.hpp"
#include "kernels/metal/metal_context.hpp"

#if defined(__APPLE__)
#include <Metal/Metal.hpp>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace kernels::deposit
{

#if defined(__APPLE__)
class MetalCubicEsirkepovDeposit
{
public:
    MetalCubicEsirkepovDeposit();

    template <std::size_t BLOCK_SIZE>
    void encode(MTL::ComputeCommandEncoder* encoder, const pico::metal_data::MetalParticleBuffer<BLOCK_SIZE>& particles, pico::metal_data::MetalFieldBuffer<BLOCK_SIZE>& fields,
                const Grid& grid, float dt) const
    {
        if (particles.active_count == 0)
        {
            return;
        }

        struct DepositParams
        {
            std::uint32_t active_count;
            std::int32_t  guard_cells;
            std::int32_t  physical_cells;
            float         dx;
            float         inv_dx;
            float         inv_dt;
        };

        const float         dx = static_cast<float>(grid.cell_size());
        const DepositParams params{
                .active_count   = static_cast<std::uint32_t>(particles.active_count),
                .guard_cells    = static_cast<std::int32_t>(grid.guard_cells()),
                .physical_cells = static_cast<std::int32_t>(grid.physical_size()),
                .dx             = dx,
                .inv_dx         = 1.0f / dx,
                .inv_dt         = 1.0f / dt,
        };

        encoder->setComputePipelineState(pso_.get());
        encoder->setBuffer(particles.cell_x.buffer(), 0, 0);
        encoder->setBuffer(particles.local_x.buffer(), 0, 1);
        encoder->setBuffer(particles.dx_step.buffer(), 0, 2);
        encoder->setBuffer(particles.mom_y.buffer(), 0, 3);
        encoder->setBuffer(particles.mom_z.buffer(), 0, 4);
        encoder->setBuffer(particles.inv_gamma.buffer(), 0, 5);
        encoder->setBuffer(particles.charge_weight.buffer(), 0, 6);

        encoder->setBuffer(fields.Jx.buffer(), 0, 7);
        encoder->setBuffer(fields.Jy.buffer(), 0, 8);
        encoder->setBuffer(fields.Jz.buffer(), 0, 9);

        encoder->setBytes(&params, sizeof(params), 10);

        const NS::UInteger tpg    = std::min<NS::UInteger>(256, pso_->maxTotalThreadsPerThreadgroup());
        const NS::UInteger groups = (params.active_count + tpg - 1) / tpg;
        encoder->dispatchThreadgroups(MTL::Size::Make(groups, 1, 1), MTL::Size::Make(tpg, 1, 1));
    }

private:
    NS::SharedPtr<MTL::ComputePipelineState> pso_;
};
#endif

} // namespace kernels::deposit