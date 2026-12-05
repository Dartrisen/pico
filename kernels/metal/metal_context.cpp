#if defined(__APPLE__)
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#endif

#include "metal_context.hpp"

#if defined(__APPLE__)
#include "rules_cc/cc/runfiles/runfiles.h"

#include <cstdlib>
#include <mach-o/dyld.h>
#include <memory>

using rules_cc::cc::runfiles::Runfiles;

namespace kernels::metal_backend
{

namespace
{

std::string resolve_metallib_path(const std::string& rlocation)
{
    if (const char* env = std::getenv("PICO_METAL_LIBRARY"))
    {
        return env;
    }

    char     exe_path[1024];
    uint32_t size = sizeof(exe_path);
    _NSGetExecutablePath(exe_path, &size);

    std::string               error{};
    std::unique_ptr<Runfiles> runfiles(Runfiles::Create(exe_path, &error));
    if (!runfiles)
    {
        runfiles.reset(Runfiles::CreateForTest(&error));
    }
    if (!runfiles)
    {
        throw std::runtime_error("Bazel runfiles init failed: " + error);
    }

    return runfiles->Rlocation(rlocation);
}

} // namespace

MetalContext& MetalContext::instance()
{
    static MetalContext ctx;
    return ctx;
}

MetalContext::MetalContext()
{
    device_ = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    if (!device_)
    {
        throw std::runtime_error("Metal GPU device is unavailable.");
    }

    queue_ = NS::TransferPtr(device_->newCommandQueue());
    if (!queue_)
    {
        throw std::runtime_error("Could not create Metal command queue.");
    }
}

NS::SharedPtr<MTL::ComputePipelineState> MetalContext::load_pipeline(const std::string& metallib_rlocation, const std::string& function_name) const
{
    const std::string metallib_path = resolve_metallib_path(metallib_rlocation);
    NS::Error*        error         = nullptr;

    auto path    = NS::RetainPtr(NS::String::string(metallib_path.c_str(), NS::UTF8StringEncoding));
    auto library = NS::TransferPtr(device_->newLibrary(path.get(), &error));
    if (!library)
    {
        std::string msg = "Could not load metallib from: " + metallib_path;
        if (error && error->localizedDescription())
        {
            msg += " (" + std::string(error->localizedDescription()->utf8String()) + ")";
        }
        throw std::runtime_error(msg);
    }

    auto fn_str = NS::RetainPtr(NS::String::string(function_name.c_str(), NS::UTF8StringEncoding));
    auto kernel = NS::TransferPtr(library->newFunction(fn_str.get()));
    if (!kernel)
    {
        throw std::runtime_error("Shader function '" + function_name + "' not found in " + metallib_path);
    }

    auto pso = NS::TransferPtr(device_->newComputePipelineState(kernel.get(), &error));
    if (!pso)
    {
        std::string msg = "Failed to create ComputePipelineState for '" + function_name + "'";
        if (error && error->localizedDescription())
        {
            msg += " (" + std::string(error->localizedDescription()->utf8String()) + ")";
        }
        throw std::runtime_error(msg);
    }

    return pso;
}

} // namespace kernels::metal_backend
#endif
