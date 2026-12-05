#pragma once

#if defined(__APPLE__)
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>

namespace kernels::metal_backend
{

#if defined(__APPLE__)
class MetalContext
{
public:
    static MetalContext& instance();

    [[nodiscard]] MTL::Device* device() const noexcept
    {
        return device_.get();
    }
    [[nodiscard]] MTL::CommandQueue* queue() const noexcept
    {
        return queue_.get();
    }

    [[nodiscard]] NS::SharedPtr<MTL::ComputePipelineState> load_pipeline(const std::string& metallib_rlocation, const std::string& function_name) const;

private:
    MetalContext();

    NS::SharedPtr<MTL::Device>       device_;
    NS::SharedPtr<MTL::CommandQueue> queue_;
};

template <typename T>
class SharedBuffer
{
public:
    SharedBuffer() = default;
    explicit SharedBuffer(std::size_t count)
    {
        resize(count);
    }

    void resize(std::size_t new_count, bool preserve_existing = false)
    {
        if (new_count <= capacity_ && buffer_)
        {
            count_ = new_count;
            return;
        }

        const std::size_t aligned_count = ((new_count + 63) / 64) * 64;
        const std::size_t byte_length   = std::max<std::size_t>(aligned_count * sizeof(T), 64);

        MTL::Device* dev     = MetalContext::instance().device();
        auto         new_buf = NS::TransferPtr(dev->newBuffer(byte_length, MTL::ResourceStorageModeShared));
        if (!new_buf)
        {
            throw std::runtime_error("SharedBuffer: failed to allocate MTL::ResourceStorageModeShared buffer.");
        }

        if (preserve_existing && buffer_ && count_ > 0)
        {
            const std::size_t copy_count = std::min(count_, new_count);
            std::memcpy(new_buf->contents(), buffer_->contents(), copy_count * sizeof(T));
        }

        buffer_   = std::move(new_buf);
        capacity_ = aligned_count;
        count_    = new_count;
    }

    void zero_out() noexcept
    {
        if (buffer_ && count_ > 0)
        {
            std::memset(buffer_->contents(), 0, count_ * sizeof(T));
        }
    }

    [[nodiscard]] MTL::Buffer* buffer() const noexcept
    {
        return buffer_.get();
    }
    [[nodiscard]] T* data() noexcept
    {
        return buffer_ ? static_cast<T*>(buffer_->contents()) : nullptr;
    }
    [[nodiscard]] const T* data() const noexcept
    {
        return buffer_ ? static_cast<const T*>(buffer_->contents()) : nullptr;
    }
    [[nodiscard]] std::span<T> span() noexcept
    {
        return {data(), count_};
    }
    [[nodiscard]] std::span<const T> span() const noexcept
    {
        return {data(), count_};
    }
    [[nodiscard]] std::size_t size() const noexcept
    {
        return count_;
    }
    [[nodiscard]] std::size_t capacity() const noexcept
    {
        return capacity_;
    }

    T& operator[](std::size_t idx) noexcept
    {
        return data()[idx];
    }
    const T& operator[](std::size_t idx) const noexcept
    {
        return data()[idx];
    }

private:
    NS::SharedPtr<MTL::Buffer> buffer_{};
    std::size_t                count_{0};
    std::size_t                capacity_{0};
};
#endif

} // namespace kernels::metal_backend