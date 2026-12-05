#include "metal_deposit.hpp"

#if defined(__APPLE__)
namespace kernels::deposit
{

MetalCubicEsirkepovDeposit::MetalCubicEsirkepovDeposit()
{
    pso_ = kernels::metal_backend::MetalContext::instance().load_pipeline("pico/kernels/deposit/deposit.metallib", "esirkepov_deposit_cubic");
}

} // namespace kernels::deposit
#endif
