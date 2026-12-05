// kernels/boundary/metal_boundary.cpp
#include "metal_boundary.hpp"

// clang-format off
#if defined(__APPLE__)
namespace kernels::boundary
{

MetalParticleBoundary::MetalParticleBoundary()
{
    pso_ = kernels::metal_backend::MetalContext::instance().load_pipeline("pico/kernels/boundary/boundary.metallib", "advance_and_wrap_particles");
}

} // namespace kernels::boundary
#endif
// clang-format on