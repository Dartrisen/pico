// kernels/boundary/metal_boundary.hpp
#pragma once

#include "data/grid/include/grid.hpp"
#include "data/metal/metal_storage.hpp"
#include "kernels/metal/metal_context.hpp"

// clang-format off
#if defined(__APPLE__)
#include <Metal/Metal.hpp>
#endif
// clang-format on

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace kernels::boundary
{

// clang-format off
#if defined(__APPLE__)
class MetalParticleBoundary
{
public:
    MetalParticleBoundary();

    template <std::size_t BLOCK_SIZE>
    void encode(MTL::ComputeCommandEncoder* encoder, pico::metal_data::MetalParticleBuffer<BLOCK_SIZE>& particles, const Grid& grid,
                std::uint32_t boundary_type = 0u) const
    {
        if (particles.active_count == 0)
        {
            return;
        }

        struct BoundaryParams
        {
            std::uint32_t active_count;
            std::int32_t  physical_cells;
            float         inv_dx;
            std::uint32_t boundary_type;
        };

        const BoundaryParams params{
            .active_count   = static_cast<std::uint32_t>(particles.active_count),
            .physical_cells = static_cast<std::int32_t>(grid.physical_size()),
            .inv_dx         = static_cast<float>(1.0 / grid.cell_size()),
            .boundary_type  = boundary_type,
        };

        encoder->setComputePipelineState(pso_.get());
        encoder->setBuffer(particles.cell_x.buffer(), 0, 0);
        encoder->setBuffer(particles.local_x.buffer(), 0, 1);
        encoder->setBuffer(particles.dx_step.buffer(), 0, 2);
        encoder->setBuffer(particles.mom_x.buffer(), 0, 3);
        encoder->setBytes(&params, sizeof(params), 4);

        const NS::UInteger tpg    = std::min<NS::UInteger>(256, pso_->maxTotalThreadsPerThreadgroup());
        const NS::UInteger groups = (params.active_count + tpg - 1) / tpg;
        encoder->dispatchThreadgroups(MTL::Size::Make(groups, 1, 1), MTL::Size::Make(tpg, 1, 1));
    }

private:
    NS::SharedPtr<MTL::ComputePipelineState> pso_;
};
#endif
// clang-format on

} // namespace kernels::boundary