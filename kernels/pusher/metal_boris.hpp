#pragma once

#include "data/field/include/field_em.hpp"
#include "data/particle/include/particle_system.hpp"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <cstddef>
#include <memory>

namespace kernels::pusher
{

template <std::size_t BLOCK_SIZE>
class MetalRelativisticBorisPusher
{
public:
    MetalRelativisticBorisPusher();
    ~MetalRelativisticBorisPusher();

    MetalRelativisticBorisPusher(const MetalRelativisticBorisPusher&)            = delete;
    MetalRelativisticBorisPusher& operator=(const MetalRelativisticBorisPusher&) = delete;

    MetalRelativisticBorisPusher(MetalRelativisticBorisPusher&&) noexcept;
    MetalRelativisticBorisPusher& operator=(MetalRelativisticBorisPusher&&) noexcept;

    void push_block(particle::ParticleBlock<BLOCK_SIZE>& pb, const FieldScratch<BLOCK_SIZE>& fs, float dt, float q_over_m) const;
    void sync() const;

private:
    struct StagingState;

    NS::SharedPtr<MTL::Device>               device_;
    NS::SharedPtr<MTL::CommandQueue>         command_queue_;
    NS::SharedPtr<MTL::ComputePipelineState> pipeline_state_;
    std::unique_ptr<StagingState>            state_;
};

} // namespace kernels::pusher