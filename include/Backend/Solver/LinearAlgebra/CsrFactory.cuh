/**
 * @file include/Backend/Solver/LinearAlgebra/CsrFactory.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供设备 CSR 工厂的兼容入口。
 *
 * @details 通过原有 Backend 路径导入 Core 的设备 CSR
 * 构造函数，调用方可提交持有全局设备内存的行指针、列索引及数值缓冲区。
 *
 * Core 校验同设备、长度及索引结构后移动缓冲区并返回矩阵。调用方继续负责数据生成及资源生命周期。
 */
#pragma once
#include <Core/Operators/Sparse/CsrFactory.cuh>
