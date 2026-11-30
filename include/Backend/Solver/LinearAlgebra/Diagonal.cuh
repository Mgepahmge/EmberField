/**
 * @file include/Backend/Solver/LinearAlgebra/Diagonal.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供 CSR 逆对角线计算的兼容入口。
 *
 * @details 该头文件导入 Core 的逆对角线提取函数。计算按行合并同一对角位置的贡献，再校验对角值和倒数的可表示性。
 *
 * 调用方得到独立的全局设备向量，可把倒数作为对角预条件或平滑动作的数据来源。
 */
#pragma once
#include <Core/Algorithms/Solver/Diagonal.cuh>
