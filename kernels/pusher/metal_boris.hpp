#pragma once

#include "data/field/include/field_em.hpp"
#include "data/metal/metal_storage.hpp"
#include "data/particle/include/particle_system.hpp"

// clang-format off
#if defined(__APPLE__)
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#endif
// clang-format on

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

    // clang-format off
    #if defined(__APPLE__)
    void encode(MTL::ComputeCommandEncoder* encoder, pico::metal_data::MetalParticleBuffer<BLOCK_SIZE>& particles, float dt) const;
    #endif
    // clang-format on

    void push_block(particle::ParticleBlock<BLOCK_SIZE>& pb, const FieldScratch<BLOCK_SIZE>& fs, float dt, float q_over_m) const;
    void sync() const;

private:
    struct StagingState;

    // clang-format off
    #if defined(__APPLE__)
    MTL::Device*                             device_{nullptr};
    MTL::CommandQueue*                       command_queue_{nullptr};
    NS::SharedPtr<MTL::ComputePipelineState> pipeline_state_{};
    #endif
    // clang-format on
    std::unique_ptr<StagingState> state_;
};

} // namespace kernels::pusher