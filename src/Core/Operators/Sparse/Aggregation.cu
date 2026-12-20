/**
 * @file src/Core/Operators/Sparse/Aggregation.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 集中管理计算核启动方式，不拥有缓冲区。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */

/**
 * @namespace emberfield::operators::aggregation
 * @brief 执行稀疏强连接、聚集和层间转移。
 */

#include <Core/Kernel/Sparse/Aggregation.cuh>
#include <Core/Operators/Sparse/Aggregation.cuh>
#include <algorithm>
#include "ConvertLaunch.cuh"

namespace emberfield::operators::aggregation {
    namespace {
        unsigned grid(std::size_t n) { return static_cast<unsigned>((n + 255) / 256); }
    } // namespace

    using Key = unsigned long long;

    void mapEntries(int n, const int* rowOffsets, const int* columnIndices, const double* entries, const int* map,
                    Key* keys, double* values, int bits) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::mapEntries<<<grid(n), 256>>>(n, rowOffsets, columnIndices, entries, map, keys, values,
                                                           bits);
    }

    void unpack(int nnz, const Key* keys, const double* v, int* counts, int* columnIndices, double* entries, int bits) {
        if (nnz == 0) {
            return;
        }
        kernels::aggregation::unpack<<<grid(nnz), 256>>>(nnz, keys, v, counts, columnIndices, entries, bits);
    }

    void validate(int n, const int* rowOffsets, const int* columnIndices, const double* a, int* bad, double* maximum) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::validate<<<grid(n), 256>>>(n, rowOffsets, columnIndices, a, bad, maximum);
    }

    void checkCanonical(int n, int nnz, const int* rowOffsets, const int* columnIndices, const double* entries,
                        int* flags) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::checkCanonical<<<grid(n), 256>>>(n, nnz, rowOffsets, columnIndices, entries, flags);
    }

    void strength(int n, const int* rowOffsets, const int* columnIndices, const double* entries, const double* maximum,
                  double threshold, Key* keys, double* weights, int* count, int bits) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::strength<<<grid(n), 256>>>(n, rowOffsets, columnIndices, entries, maximum, threshold,
                                                         keys, weights, count, bits);
    }

    void propose(int n, const int* rowOffsets, const int* columnIndices, const double* weights, const int* mate,
                 int* proposal) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::propose<<<grid(n), 256>>>(n, rowOffsets, columnIndices, weights, mate, proposal);
    }

    void accept(int n, const int* proposal, int* mate) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::accept<<<grid(n), 256>>>(n, proposal, mate);
    }

    void roots(int n, const int* mate, int* flags) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::roots<<<grid(n + 1), 256>>>(n, mate, flags);
    }

    void assign(int n, const int* mate, const int* prefix, int* map) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::assign<<<grid(n), 256>>>(n, mate, prefix, map);
    }

    void compose(int n, int* map, const int* second) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::compose<<<grid(n), 256>>>(n, map, second);
    }

    void mapGraph(int n, const int* rowOffsets, const int* columnIndices, const double* entries, const int* map,
                  int* offsets, Key* keys, double* values, int bits) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::mapGraph<<<grid(n), 256>>>(n, rowOffsets, columnIndices, entries, map, offsets, keys,
                                                         values, bits);
    }

    void slotMembers(int n, const int* map, int* sizes, int* members) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::slotMembers<<<grid(n), 256>>>(n, map, sizes, members);
    }

    void sortMembers(int n, const int* sizes, int* members) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::sortMembers<<<grid(n), 256>>>(n, sizes, members);
    }

    void proposeAbsorption(int n, const int* rowOffsets, const int* columnIndices, const double* weights,
                           const int* map, const int* sizes, int* proposal, double* scores) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::proposeAbsorption<<<grid(n), 256>>>(n, rowOffsets, columnIndices, weights, map, sizes,
                                                                  proposal, scores);
    }

    void acceptAbsorption(int coarse, const int* rowOffsets, const int* columnIndices, const int* sizes,
                          const int* members, const int* proposal, const double* scores, int* nextMap) {
        if (coarse == 0) {
            return;
        }
        kernels::aggregation::acceptAbsorption<<<grid(coarse), 256>>>(coarse, rowOffsets, columnIndices, sizes, members,
                                                                      proposal, scores, nextMap);
    }

    void occupied(int n, const int* sizes, int* flags) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::occupied<<<grid(n + 1), 256>>>(n, sizes, flags);
    }

    void packMembers(int coarse, const int* sizes, const int* slots, const int* offsets, int* out, int* histogram) {
        if (coarse == 0) {
            return;
        }
        kernels::aggregation::packMembers<<<grid(coarse), 256>>>(coarse, sizes, slots, offsets, out, histogram);
    }

    void factor(int n, const int* rowOffsets, const int* columnIndices, const double* a, double* lu, int* pivots,
                int* bad) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::factor<<<1, 64>>>(n, rowOffsets, columnIndices, a, lu, pivots, bad);
    }

    void triangular(int n, const double* lu, const int* pivots, const float* b, float* x) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::triangular<<<1, 64>>>(n, lu, pivots, b, x);
    }

    void triangular(int n, const double* lu, const int* pivots, const double* b, double* x) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::triangular<<<1, 64>>>(n, lu, pivots, b, x);
    }

    void restrictKernel(int n, const int* rowOffsets, const int* members, const float* fine, float* coarse) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::restrictKernel<<<grid(n), 256>>>(n, rowOffsets, members, fine, coarse);
    }

    void restrictKernel(int n, const int* rowOffsets, const int* members, const double* fine, double* coarse) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::restrictKernel<<<grid(n), 256>>>(n, rowOffsets, members, fine, coarse);
    }

    void prolongKernel(int n, const int* map, const float* coarse, float* fine) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::prolongKernel<<<grid(n), 256>>>(n, map, coarse, fine);
    }

    void prolongKernel(int n, const int* map, const double* coarse, double* fine) {
        if (n == 0) {
            return;
        }
        kernels::aggregation::prolongKernel<<<grid(n), 256>>>(n, map, coarse, fine);
    }

    /*!
     * @brief 提交设备数组的逐元素类型转换。
     * @tparam A 输入元素类型。
     * @tparam B 可从 A 转换的输出元素类型。
     * @param[in] n 元素数，零表示无需计算。
     * @param[in] in 长度为 n 的设备输入数组。
     * @param[out] out 长度为 n 的设备输出数组。
     * @pre 输入值须可安全转换为目标类型，输入输出不得部分重叠。
     * @note 无返回值。通过默认流提交，调用方同步后读取输出。
     */
    void detail::convertNumeric(size_t n, const float* in, float* out) { launchConvert(n, in, out, grid(n)); }

    void detail::convertNumeric(size_t n, const float* in, double* out) { launchConvert(n, in, out, grid(n)); }

    void detail::convertNumeric(size_t n, const float* in, std::int32_t* out) { launchConvert(n, in, out, grid(n)); }

    void detail::convertNumeric(size_t n, const float* in, std::int64_t* out) { launchConvert(n, in, out, grid(n)); }

    void detail::convertNumeric(size_t n, const double* in, float* out) { launchConvert(n, in, out, grid(n)); }

    void detail::convertNumeric(size_t n, const double* in, double* out) { launchConvert(n, in, out, grid(n)); }

    void detail::convertNumeric(size_t n, const double* in, std::int32_t* out) { launchConvert(n, in, out, grid(n)); }

    void detail::convertNumeric(size_t n, const double* in, std::int64_t* out) { launchConvert(n, in, out, grid(n)); }

    void detail::convertNumeric(size_t n, const std::int32_t* in, float* out) { launchConvert(n, in, out, grid(n)); }

    void detail::convertNumeric(size_t n, const std::int32_t* in, double* out) { launchConvert(n, in, out, grid(n)); }

    void detail::convertNumeric(size_t n, const std::int32_t* in, std::int32_t* out) {
        launchConvert(n, in, out, grid(n));
    }

    void detail::convertNumeric(size_t n, const std::int32_t* in, std::int64_t* out) {
        launchConvert(n, in, out, grid(n));
    }

    void detail::convertNumeric(size_t n, const std::int64_t* in, float* out) { launchConvert(n, in, out, grid(n)); }

    void detail::convertNumeric(size_t n, const std::int64_t* in, double* out) { launchConvert(n, in, out, grid(n)); }

    void detail::convertNumeric(size_t n, const std::int64_t* in, std::int32_t* out) {
        launchConvert(n, in, out, grid(n));
    }

    void detail::convertNumeric(size_t n, const std::int64_t* in, std::int64_t* out) {
        launchConvert(n, in, out, grid(n));
    }


} // namespace emberfield::operators::aggregation
