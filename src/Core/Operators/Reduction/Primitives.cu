/**
 * @file src/Core/Operators/Reduction/Primitives.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief CUB数学库封装，不分配或缓存资源。
 *
 * @details 将计算请求转成设备操作，借用调用方提供的执行资源。
 */
#include <Core/Kernel/Reduction/Functors.cuh>
#include <Core/Operators/Reduction/Primitives.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>

namespace emberfield::operators::reduction {
    cudaError_t exclusiveSum(void* scratch, std::size_t& bytes, const int* in, int* out, int n) {
        return cub::DeviceScan::ExclusiveSum(scratch, bytes, in, out, n);
    }

    cudaError_t inclusiveSum(void* scratch, std::size_t& bytes, const std::size_t* in, std::size_t* out,
                             std::size_t n) {
        return cub::DeviceScan::InclusiveSum(scratch, bytes, in, out, n);
    }

    cudaError_t sortPairs(void* scratch, std::size_t& bytes, const unsigned long long* inKeys,
                          unsigned long long* outKeys, const double* inValues, double* outValues, int n, int beginBit,
                          int endBit) {
        return cub::DeviceRadixSort::SortPairs(scratch, bytes, inKeys, outKeys, inValues, outValues, n, beginBit,
                                               endBit);
    }

    cudaError_t reduceByKey(void* scratch, std::size_t& bytes, const unsigned long long* inKeys,
                            unsigned long long* outKeys, const double* inValues, double* outValues, int* count,
                            bool maximum, int n) {
        if (maximum) {
            return cub::DeviceReduce::ReduceByKey(scratch, bytes, inKeys, outKeys, inValues, outValues, count,
                                                  kernels::reduction::Maximum{}, n);
        }
        return cub::DeviceReduce::ReduceByKey(scratch, bytes, inKeys, outKeys, inValues, outValues, count,
                                              kernels::reduction::Sum{}, n);
    }
} // namespace emberfield::operators::reduction
