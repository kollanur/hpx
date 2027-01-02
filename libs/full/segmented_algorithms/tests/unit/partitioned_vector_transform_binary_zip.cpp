//  Copyright (c) 2027 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A binary transform that writes to two partitioned_vectors at once, through a
// zip_iterator.

#include <hpx/config.hpp>
#if !defined(HPX_COMPUTE_DEVICE_CODE)
#include <hpx/hpx_main.hpp>
#include <hpx/include/parallel_transform.hpp>
#include <hpx/include/partitioned_vector_predef.hpp>
#include <hpx/include/runtime.hpp>
#include <hpx/modules/datastructures.hpp>
#include <hpx/modules/iterator_support.hpp>
#include <hpx/modules/testing.hpp>

#include <cstddef>
#include <iterator>
#include <numeric>
#include <vector>

struct sum_and_difference
{
    template <typename T1, typename T2>
    hpx::tuple<int, int> operator()(T1 const& v1, T2 const& v2) const
    {
        return hpx::tuple<int, int>(
            static_cast<int>(v1 + v2), static_cast<int>(v1 - v2));
    }
};

template <typename Policy>
void test_transform_zip(Policy const& policy, std::size_t size,
    hpx::container_distribution_policy const& in,
    hpx::container_distribution_policy const& out)
{
    hpx::partitioned_vector<int> v(size, in);
    hpx::partitioned_vector<int> w(size, 1, in);
    hpx::partitioned_vector<int> x(size, out);
    hpx::partitioned_vector<int> y(size, out);

    std::vector<std::size_t> positions(size);
    std::iota(positions.begin(), positions.end(), std::size_t(0));
    std::vector<int> values(size);
    std::iota(values.begin(), values.end(), 0);
    v.set_values(hpx::launch::sync, positions, values);

    auto const dest = hpx::util::zip_iterator(x.begin(), y.begin());

    auto const check_result = [&](auto const& result) {
        HPX_TEST(result.in1 == v.end());
        HPX_TEST(result.in2 == w.end());
        HPX_TEST(
            result.out == std::next(dest, static_cast<std::ptrdiff_t>(size)));
    };

    auto result = hpx::transform(
        policy, v.begin(), v.end(), w.begin(), dest, sum_and_difference());
    if constexpr (hpx::is_async_execution_policy_v<Policy>)
    {
        check_result(result.get());
    }
    else
    {
        check_result(result);
    }

    auto const sums = x.get_values(hpx::launch::sync, positions);
    auto const differences = y.get_values(hpx::launch::sync, positions);
    for (std::size_t i = 0; i != size; ++i)
    {
        HPX_TEST_EQ(sums[i], static_cast<int>(i) + 1);
        HPX_TEST_EQ(differences[i], static_cast<int>(i) - 1);
    }
}

int main()
{
    std::vector<hpx::id_type> const localities = hpx::find_all_localities();
    std::vector<hpx::id_type> const reversed(
        localities.rbegin(), localities.rend());

    std::size_t const size = 1007;
    std::size_t const parts = localities.size();

    auto const in = hpx::container_layout(parts, localities);

    auto const test_policies = [&](auto const& out) {
        using namespace hpx::execution;
        test_transform_zip(seq, size, in, out);
        test_transform_zip(par, size, in, out);
        test_transform_zip(seq(task), size, in, out);
        test_transform_zip(par(task), size, in, out);
    };

    // the inputs are on the locality of the output
    test_policies(hpx::container_layout(parts, localities));
    // they are on another one
    test_policies(hpx::container_layout(parts, reversed));
    // and their partitions are different, too
    test_policies(hpx::container_layout(2 * parts + 1, reversed));

    return hpx::util::report_errors();
}

#endif