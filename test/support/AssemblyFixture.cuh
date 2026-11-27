#pragma once
#include <Backend/FEM/Assembly/Operations.cuh>
#include <gtest/gtest.h>
namespace assemblyfixture {


    template <emberfield::BufferElement T>
    std::vector<T> host(const emberfield::CudaBuffer<T>& b) {
        std::vector<T> v(b.size());
        b.copyToHost(v);
        return v;
    }


    inline std::vector<double> dense(const emberfield::assembly::Matrix& a) {
        auto r = host(a.rowOffsets()), c = host(a.columnIndices());
        auto v = host(a.values());
        std::vector<double> out(a.rowCount() * a.columnCount(), 0);
        for (std::size_t i = 0; i < a.rowCount(); ++i) {
            for (auto j = r[i]; j < r[i + 1]; ++j) {
                out[i * a.columnCount() + c[j]] += v[j];
            }
        }
        return out;
    }


    inline emberfield::assembly::Matrix matrix(std::size_t n, std::vector<double> v) {
        std::vector<emberfield::assembly::Index> r(n + 1), c(n * n);
        for (std::size_t i = 0; i <= n; ++i) {
            r[i] = i * n;
        }
        for (std::size_t i = 0; i < n * n; ++i) {
            c[i] = i % n;
        }
        return {n, n, r, c, v};
    }


    inline void expectNear(const std::vector<double>& a, const std::vector<double>& b) {
        ASSERT_EQ(a.size(), b.size());
        for (std::size_t i = 0; i < a.size(); ++i) {
            EXPECT_NEAR(a[i], b[i], 2e-11 * std::max(1., std::abs(b[i]))) << i;
        }
    }

    class GpuAssembly : public testing::Test {
    protected:
        void SetUp() override {
            int n = 0;
            if (cudaGetDeviceCount(&n) != cudaSuccess || !n) {
                GTEST_SKIP() << "CUDA设备不可用";
            }
        }
    };
} // namespace assemblyfixture
