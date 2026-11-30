/**
 * @file include/Core/Operators/Reduction/Primitives.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 封装设备扫描、排序和规约的执行入口。
 *
 * @details
 * 原语支持先查询临时字节数再在已分配工作区内运行。输入输出的对齐、有效项数、设备和完成同步由相应上层调用路径协调。
 */
/**
 * @namespace emberfield::operators::reduction
 * @brief 提供设备规约所需的函数或执行接口。
 */

#pragma once
#include <cstddef>
#include <cuda_runtime_api.h>
namespace emberfield::operators::reduction {
    /*!
     * @brief 排他前缀和，scratch空时仅查询所需字节数。
     * @param[in] scratch 借用空间或空。
     * @param[in] bytes 输入容量/输出需求。
     * @param[in] in 输入。
     * @param[out] out 输出。
     * @param[in] n 长度。
     * @pre 地址有效，非查询时容量充足，同默认流同设备。
     * @return CUDA状态。
     * @code
     * exclusiveSum(nullptr,bytes,in,out,n);
     * @endcode
     */
    cudaError_t exclusiveSum(void* scratch, std::size_t& bytes, const int* in, int* out, int n);
    /*!
     * @brief 包含当前位置的前缀和，scratch空时查询。
     * @param[in] scratch 借用空间。
     * @param[in] bytes 容量/需求。
     * @param[in] in 输入。
     * @param[out] out 输出。
     * @param[in] n 长度。
     * @pre 查询或同设备充分存储。
     * @return CUDA状态。
     * @code
     * inclusiveSum(nullptr,bytes,in,out,n);
     * @endcode
     */
    cudaError_t inclusiveSum(void* scratch, std::size_t& bytes, const std::size_t* in, std::size_t* out, std::size_t n);
    /*!
     * @brief 排序坐标键和数值，scratch空时查询。
     * @param[in] scratch 空间。
     * @param[in] bytes 容量/需求。
     * @param[in] inKeys 输入键。
     * @param[out] outKeys 输出键。
     * @param[in] inValues 输入值。
     * @param[out] outValues 输出值。
     * @param[in] n 条目数。
     * @param[in] beginBit 起始位。
     * @param[in] endBit 结束位。
     * @pre 同设备，输出不交叠，位区间有效。
     * @return CUDA状态。
     * @code
     * sortPairs(nullptr,bytes,ik,ok,iv,ov,n,0,64);
     * @endcode
     */
    cudaError_t sortPairs(void* scratch, std::size_t& bytes, const unsigned long long* inKeys,
                          unsigned long long* outKeys, const double* inValues, double* outValues, int n, int beginBit,
                          int endBit);
    /*!
     * @brief 对已排序键归并，scratch空时查询，唯一数在设备返回。
     * @param[in] scratch 空间。
     * @param[in] bytes 容量/需求。
     * @param[in] inKeys 输入键。
     * @param[in] outKeys 唯一键。
     * @param[in] inValues 输入值。
     * @param[in] outValues 归并值。
     * @param[in] count 设备唯一数输出。
     * @param[in] maximum true取最大，false求和。
     * @param[in] n 条目数。
     * @pre 同设备有效数组及空间，输入已按键排序。
     * @return CUDA状态。
     * @code
     * reduceByKey(nullptr,bytes,ik,ok,iv,ov,count,false,n);
     * @endcode
     */
    cudaError_t reduceByKey(void* scratch, std::size_t& bytes, const unsigned long long* inKeys,
                            unsigned long long* outKeys, const double* inValues, double* outValues, int* count,
                            bool maximum, int n);
} // namespace emberfield::operators::reduction
