/**
 * @file include/Backend/Solver/LinearAlgebra/LinearAlgebra.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 汇集 Backend 公开线性代数入口。
 *
 * @details 本头文件导入向量、稠密及稀疏矩阵操作，也提供迭代上下文、逆对角和小规模 LU
 * 入口。算法使用的低层执行视图仍通过具体组件借出。
 *
 * 使用方可按需包含独立头文件，或者通过此入口获取线性代数常用组合。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/CoarseLu.cuh>
#include <Backend/Solver/LinearAlgebra/Diagonal.cuh>
#include <Backend/Solver/LinearAlgebra/IterationContext.cuh>
#include <Backend/Solver/LinearAlgebra/Operations.cuh>
#include <Backend/Solver/LinearAlgebra/Operators.cuh>
