#pragma once

#include "data/grid/include/grid.hpp"
#include "data/metal/metal_storage.hpp"
#include "kernels/metal/metal_context.hpp"

#if defined(__APPLE__)
#include <Metal/Metal.hpp>
#endif

#include <cstddef>
#include <cstdint>

namespace kernels::gather
{

#if defined(__APPLE__)
class MetalCubicGather
{
public:
    MetalCubicGather();

    template <std::size_t BLOCK_SIZE>
    void encode(MTL::ComputeCommandEncoder* encoder, const pico::metal_data::MetalParticleBuffer<BLOCK_SIZE>& particles,
                const pico::metal_data::MetalFieldBuffer<BLOCK_SIZE>& fields, const Grid& grid) const
    {
        if (particles.active_count == 0)
        {
            return;
        }

        struct GatherParams
        {
            std::uint32_t active_count;
            std::int32_t  guard_cells;
            std::int32_t  physical_cells;
        };

        const GatherParams params{
                .active_count   = static_cast<std::uint32_t>(particles.active_count),
                .guard_cells    = static_cast<std::int32_t>(grid.guard_cells()),
                .physical_cells = static_cast<std::int32_t>(grid.physical_size()),
        };

        encoder->setComputePipelineState(pso_.get());
        encoder->setBuffer(particles.cell_x.buffer(), 0, 0);
        encoder->setBuffer(particles.local_x.buffer(), 0, 1);

        encoder->setBuffer(fields.Ex.buffer(), 0, 2);
        encoder->setBuffer(fields.Ey.buffer(), 0, 3);
        encoder->setBuffer(fields.Ez.buffer(), 0, 4);
        encoder->setBuffer(fields.Bx.buffer(), 0, 5);
        encoder->setBuffer(fields.By.buffer(), 0, 6);
        encoder->setBuffer(fields.Bz.buffer(), 0, 7);

        encoder->setBuffer(particles.scratch_Ex.buffer(), 0, 8);
        encoder->setBuffer(particles.scratch_Ey.buffer(), 0, 9);
        encoder->setBuffer(particles.scratch_Ez.buffer(), 0, 10);
        encoder->setBuffer(particles.scratch_Bx.buffer(), 0, 11);
        encoder->setBuffer(particles.scratch_By.buffer(), 0, 12);
        encoder->setBuffer(particles.scratch_Bz.buffer(), 0, 13);

        encoder->setBytes(&params, sizeof(params), 14);

        const NS::UInteger tpg    = std::min<NS::UInteger>(256, pso_->maxTotalThreadsPerThreadgroup());
        const NS::UInteger groups = (params.active_count + tpg - 1) / tpg;
        encoder->dispatchThreadgroups(MTL::Size::Make(groups, 1, 1), MTL::Size::Make(tpg, 1, 1));
    }

private:
    NS::SharedPtr<MTL::ComputePipelineState> pso_;
};
#endif

} // namespace kernels::gather