/**
 * @file include/Backend/Solver/LinearAlgebra/Backend.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供旧线性代数内部头文件路径的兼容入口。
 *
 * @details 该头文件导入 Core 的 CUDA 数学库运算接口。各类句柄由 Core/DataStructure/Execution 提供类型化所有权，
 * 具体计算由 Core/Operators 实现。
 *
 * Backend 的调用方通过公开线性代数接口取得尺寸检查、策略转换和结果对象。
 */
#pragma once
#include <Core/Operators/LibraryOperations.cuh>
