#include "metal_gather.hpp"

#if defined(__APPLE__)
namespace kernels::gather
{

MetalCubicGather::MetalCubicGather()
{
    pso_ = kernels::metal_backend::MetalContext::instance().load_pipeline("pico/kernels/gather/gather.metallib", "gather_fields_cubic");
}

} // namespace kernels::gather
#endif
