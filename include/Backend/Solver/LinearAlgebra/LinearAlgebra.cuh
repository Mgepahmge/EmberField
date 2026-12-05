/**
 * @file include/Backend/Solver/LinearAlgebra/LinearAlgebra.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 汇集 Backend 的线性代数入口。
 *
 * @details 一次性引入按值返回的运算、表达式重载、迭代上下文、逆对角和主机粗层 LU。重复计算同一 CSR 的乘积可使用
 * IterationContext 复用计划。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/CoarseLu.cuh>
#include <Backend/Solver/LinearAlgebra/Diagonal.cuh>
#include <Backend/Solver/LinearAlgebra/IterationContext.cuh>
#include <Backend/Solver/LinearAlgebra/Operations.cuh>
#include <Backend/Solver/LinearAlgebra/Operators.cuh>
