#pragma once

#include <cmath>

namespace kernels::shapes
{

template <int Order>
struct SplineTraits;

template <>
struct SplineTraits<1>
{
    static constexpr int support = 2;
};
template <>
struct SplineTraits<2>
{
    static constexpr int support = 3;
};
template <>
struct SplineTraits<3>
{
    static constexpr int support = 4;
};

template <int Order>
struct SplineShape
{
    static constexpr int S = SplineTraits<Order>::support;

    struct Result
    {
        int   i0;
        float w[S];
    };

    [[gnu::always_inline]]
    static inline Result evaluate_normalized(double x) noexcept
    {
        Result result;

        const int    i = static_cast<int>(std::floor(x));
        const double f = x - static_cast<double>(i);

        result.i0 = i - (S - 1) / 2;

        if constexpr (Order == 1)
        {
            result.w[0] = static_cast<float>(1.0 - f);
            result.w[1] = static_cast<float>(f);
        }
        else if constexpr (Order == 2)
        {
            const double fm = 1.0 - f;
            const double fp = f - 0.5;

            result.w[0] = static_cast<float>(0.5 * fm * fm);
            result.w[1] = static_cast<float>(0.75 - fp * fp);
            result.w[2] = static_cast<float>(0.5 * f * f);
        }
        else if constexpr (Order == 3)
        {
            constexpr double inv6 = 1.0 / 6.0;

            const double f2 = f * f;
            const double f3 = f2 * f;

            const double fm  = 1.0 - f;
            const double fm2 = fm * fm;
            const double fm3 = fm2 * fm;

            result.w[0] = static_cast<float>(inv6 * fm3);
            result.w[1] = static_cast<float>(inv6 * (4.0 - 6.0 * f2 + 3.0 * f3));
            result.w[2] = static_cast<float>(inv6 * (4.0 - 6.0 * fm2 + 3.0 * fm3));
            result.w[3] = static_cast<float>(inv6 * f3);
        }

        return result;
    }
};

} // namespace kernels::shapes
