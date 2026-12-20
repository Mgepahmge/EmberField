/**
 * @file include/Core/Operators/Sparse/LibraryPhases.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 将 cuSPARSE 的多阶段运算分拆为可重用调用。
 *
 * @details 各入口按底层签名转发调用，借用句柄、描述符、数组和阶段所需的设备工作区。
 * 每次调用直接返回 cuSPARSE 状态。调用方保持资源有效，满足该阶段的形状、
 * CUDA 设备、执行流和句柄指针模式约定，并在消费输出或释放资源前按需要建立同步依赖。
 * 多阶段运算沿用所需的描述符、算法配置和工作区，具体顺序见各阶段的说明。
 */
/**
 * @namespace emberfield::operators::sparse
 * @brief 执行稀疏矩阵与向量运算。
 */

#pragma once
#include <concepts>
#include <cusparse.h>
#include <utility>

namespace emberfield::operators::sparse {
    /*!
     * @brief 查询指定 SpMV 配置的设备暂存容量。
     *
     * @details
     * 借用稀疏矩阵和两个稠密向量描述符，按操作方向、计算精度及算法查询字节数。查询与后续执行使用相容的描述符及系数配置。
     *
     * @tparam Args 可转发至对应 cuSPARSE 入口的实参类型。
     * @param[in,out] args
     * 按底层参数顺序传入。句柄、转置模式、alpha、矩阵描述符、输入描述符、beta、输出描述符、计算类型、算法和主机字节数输出。
     * @return cuSPARSE 状态。
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseSpMV_bufferSize), Args...>
    cusparseStatus_t spmvSize(Args&&... args) {
        return ::cusparseSpMV_bufferSize(std::forward<Args>(args)...);
    }

    /*!
     * @brief 提交预配置的稀疏矩阵向量乘法。
     *
     * @details 使用已绑定向量位置的描述符计算
     * y←alpha*op(A)*x+beta*y，借用已查询容量的工作区。更换向量时由调用方先重绑描述符。
     *
     * @tparam Args 可转发至对应 cuSPARSE 入口的实参类型。
     * @param[in,out] args
     * 按底层参数顺序传入。句柄、操作方向、两项系数、稀疏及稠密向量描述符、计算类型、算法和设备暂存。
     * @return cuSPARSE 状态。
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseSpMV), Args...>
    cusparseStatus_t spmv(Args&&... args) {
        return ::cusparseSpMV(std::forward<Args>(args)...);
    }

    /*!
     * @brief 查询稀疏矩阵与稠密矩阵相乘的工作区容量。
     *
     * @details 两份稠密描述符同时携带形状、主维距和布局。查询采用与执行相容的转置模式、数据类型和算法。
     *
     * @tparam Args 可转发至对应 cuSPARSE 入口的实参类型。
     * @param[in,out] args
     * 按底层参数顺序传入。句柄、两操作方向、alpha、稀疏矩阵和右矩阵描述符、beta、输出描述符、精度、算法和主机字节数输出。
     * @return cuSPARSE 状态。
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseSpMM_bufferSize), Args...>
    cusparseStatus_t spmmSize(Args&&... args) {
        return ::cusparseSpMM_bufferSize(std::forward<Args>(args)...);
    }

    /*!
     * @brief 提交稀疏矩阵与稠密矩阵的乘法。
     *
     * @details 按描述符中实际行距和布局读写矩阵，计算
     * C←alpha*op(A)*op(B)+beta*C。工作区由查询阶段确定，输入和输出须在设备工作完成前有效。
     *
     * @tparam Args 可转发至对应 cuSPARSE 入口的实参类型。
     * @param[in,out] args 按底层参数顺序传入。句柄、两操作方向、标量、三个矩阵描述符、精度、算法和设备暂存。
     * @return cuSPARSE 状态。
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseSpMM), Args...>
    cusparseStatus_t spmm(Args&&... args) {
        return ::cusparseSpMM(std::forward<Args>(args)...);
    }

    /*!
     * @brief 查询单精度 GEAM2 稀疏加法工作区。
     *
     * @details 以两份同形输入矩阵的 CSR 和标量配置查询容量。后续结构阶段使用此缓冲确定输出行偏移及实际条目数。
     *
     * @tparam Args 可转发至对应 cuSPARSE 入口的实参类型。
     * @param[in,out] args 按底层参数顺序传入。句柄、矩阵维度、标量、两路 CSR
     * 描述符与数组、结果描述符与数组参数、字节数地址。
     * @return cuSPARSE 状态。
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseScsrgeam2_bufferSizeExt), Args...>
    cusparseStatus_t addSizeFloat(Args&&... args) {
        return ::cusparseScsrgeam2_bufferSizeExt(std::forward<Args>(args)...);
    }

    /*!
     * @brief 查询双精度 GEAM2 稀疏加法工作区。
     *
     * @details 以两份同形输入矩阵的 CSR 和标量配置查询容量。后续结构阶段使用此缓冲确定输出行偏移及实际条目数。
     *
     * @tparam Args 可转发至对应 cuSPARSE 入口的实参类型。
     * @param[in,out] args 按底层参数顺序传入。句柄、矩阵维度、标量、两路 CSR
     * 描述符与数组、结果描述符与数组参数、字节数地址。
     * @return cuSPARSE 状态。
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseDcsrgeam2_bufferSizeExt), Args...>
    cusparseStatus_t addSizeDouble(Args&&... args) {
        return ::cusparseDcsrgeam2_bufferSizeExt(std::forward<Args>(args)...);
    }

    /*!
     * @brief 执行单精度 GEAM2 稀疏加法的数值阶段。
     *
     * @details
     * 以已得到的结果行偏移为基础，按标量系数组合输入数值，写出对应的列号与系数。调用前按结构阶段得到的条目数分配输出。
     *
     * @tparam Args 可转发至对应 cuSPARSE 入口的实参类型。
     * @param[in,out] args 按底层参数顺序传入。句柄、矩阵维度、标量、两路输入 CSR 及目标 CSR 参数、设备暂存。
     * @return cuSPARSE 状态。
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseScsrgeam2), Args...>
    cusparseStatus_t addFloat(Args&&... args) {
        return ::cusparseScsrgeam2(std::forward<Args>(args)...);
    }

    /*!
     * @brief 执行双精度 GEAM2 稀疏加法的数值阶段。
     *
     * @details
     * 以已得到的结果行偏移为基础，按标量系数组合输入数值，写出对应的列号与系数。调用前按结构阶段得到的条目数分配输出。
     *
     * @tparam Args 可转发至对应 cuSPARSE 入口的实参类型。
     * @param[in,out] args 按底层参数顺序传入。句柄、矩阵维度、标量、两路输入 CSR 及目标 CSR 参数、设备暂存。
     * @return cuSPARSE 状态。
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseDcsrgeam2), Args...>
    cusparseStatus_t addDouble(Args&&... args) {
        return ::cusparseDcsrgeam2(std::forward<Args>(args)...);
    }

    /*!
     * @brief 计算 GEAM2 结果行偏移及存储条目数。
     *
     * @details 根据输入的 CSR 模式建立加法结果结构，随后才能执行数值写入。
     *
     * @par 结构阶段与容量
     * 调用者先准备行数加一项的输出行偏移，使用工作区生成该偏移及存储条目数。
     * 然后按得到的条目数分配列和值，交给对应精度的数值阶段。
     * 如果调用方使用主机计数指针，须保持句柄处于主机指针模式。
     * 条目数表示输出结构的长度，数值相消后也可能保留显式零。
     *
     * @tparam Args 可转发至对应 cuSPARSE 入口的实参类型。
     * @param[in,out] args
     * 按底层参数顺序传入。句柄、矩阵尺寸、输入描述符及各自的条目数、偏移和列号、输出描述符及行偏移、条目数指针和工作区。
     * @return cuSPARSE 状态。
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseXcsrgeam2Nnz), Args...>
    cusparseStatus_t addNonzeros(Args&&... args) {
        return ::cusparseXcsrgeam2Nnz(std::forward<Args>(args)...);
    }

    /*!
     * @brief 查询或执行 SpGEMM 的工作估算。
     *
     * @details 本阶段把输入稀疏模式与指定配置交给库，为后续的乘积计算建立过程状态。
     *
     * @par 调用顺序
     * 1. 准备左右矩阵及结果描述符，结果初始可只有行列尺寸，条目数为零。
     * 2. 使用同一乘法过程描述符，先以空暂存指针取得估算容量。
     * 3. 分配第一阶段设备存储，保持尺寸、算法和标量配置，提交实际估算。
     * 估算成功后保留过程描述符和工作区，供 productCompute 继续使用。
     *
     * @tparam Args 可转发至对应 cuSPARSE 入口的实参类型。
     * @param[in,out] args
     * 按底层参数顺序传入。句柄、两个操作方向、标量、三个矩阵描述符、计算类型、算法、过程描述符、字节数地址和本阶段暂存。
     * @return cuSPARSE 状态。
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseSpGEMM_workEstimation), Args...>
    cusparseStatus_t productEstimate(Args&&... args) {
        return ::cusparseSpGEMM_workEstimation(std::forward<Args>(args)...);
    }

    /*!
     * @brief 查询或执行 SpGEMM 的计算阶段。
     *
     * @details 在工作估算之后计算乘积，调用者在此阶段结束后才得知实际结果规模。
     *
     * @par 接续估算并确定输出规模
     * 计算阶段也先用空暂存指针查询字节数，再提供第二块设备工作区。
     * 查询和执行都沿用估算阶段已配置的矩阵、操作方向、数据类型及算法。
     * 当前项目的默认算法路径在计算成功后从结果描述符读取行数、列数和实际条目数。
     * 若结果描述符采用 32 位索引，调用方须确认条目数可由该索引类型表示，
     * 再按结果行数加一及条目数分别准备偏移、列号和值。
     *
     * @tparam Args 可转发至对应 cuSPARSE 入口的实参类型。
     * @param[in,out] args
     * 按底层参数顺序传入。句柄、两个操作方向、标量、三个矩阵描述符、计算类型、算法、过程描述符、字节数地址和计算暂存。
     * @return cuSPARSE 状态。
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseSpGEMM_compute), Args...>
    cusparseStatus_t productCompute(Args&&... args) {
        return ::cusparseSpGEMM_compute(std::forward<Args>(args)...);
    }

    /*!
     * @brief 将 SpGEMM 的内部结果写入已绑定的输出 CSR。
     *
     * @details 接续乘积计算，将库内部结果物化到调用者提供的设备存储。
     *
     * @par 发布乘积
     * 调用前将结果描述符重绑到为本次乘积分配的三个 CSR 数组。
     * 保持乘法描述符及计算工作区存活，直到复制阶段使用完毕。
     * 该阶段生成可消费的 CSR 数据，调用方按句柄流建立依赖，
     * 在同步成功后才可从主机读取或释放相关资源。
     *
     * @tparam Args 可转发至对应 cuSPARSE 入口的实参类型。
     * @param[in,out] args 按底层参数顺序传入。句柄、两个操作方向、标量、三个矩阵描述符、计算类型、算法和原过程描述符。
     * @return cuSPARSE 状态。
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseSpGEMM_copy), Args...>
    cusparseStatus_t productCopy(Args&&... args) {
        return ::cusparseSpGEMM_copy(std::forward<Args>(args)...);
    }

    /*!
     * @brief 查询 CSR 到 CSC 转换所需的暂存容量。
     *
     * @details
     * 按尺寸、条目数、索引基准、转换动作和算法查询。调用方使用同一配置执行转换，并提前准备足够容量的目标偏移、索引和值。
     *
     * @tparam Args 可转发至对应 cuSPARSE 入口的实参类型。
     * @param[in,out] args 按底层参数顺序传入。源 CSR 与目标 CSC
     * 的尺寸及数组、句柄、精度、动作、索引基准、算法和字节数输出。
     * @return cuSPARSE 状态。
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseCsr2cscEx2_bufferSize), Args...>
    cusparseStatus_t transposeSize(Args&&... args) {
        return ::cusparseCsr2cscEx2_bufferSize(std::forward<Args>(args)...);
    }

    /*!
     * @brief 提交 CSR 到 CSC 转换。
     *
     * @details 将原矩阵条目按列组织，使得到的 CSC 数组可供原布局或转置路径使用。
     *
     * @par 结果解释
     * 对 m×n 输入，输出列偏移长度为 n+1，行索引和值的容量由输入存储项数决定。
     * 在转置用途下，输出列偏移解释为 n×m 转置矩阵的行偏移，
     * 原行索引解释为转置的列号。保留原布局的消费者也可直接把它视为 CSC。
     * 数值路径的动作、索引基准和转换算法须与工作区查询一致。
     *
     * @tparam Args 可转发至对应 cuSPARSE 入口的实参类型。
     * @param[in,out] args 按底层参数顺序传入。句柄、源 CSR 及目标 CSC
     * 数组、维度与条目数、精度、动作、索引基准、算法和设备暂存。
     * @return cuSPARSE 状态。
     */
    template <class... Args>
        requires std::invocable<decltype(&::cusparseCsr2cscEx2), Args...>
    cusparseStatus_t transpose(Args&&... args) {
        return ::cusparseCsr2cscEx2(std::forward<Args>(args)...);
    }
} // namespace emberfield::operators::sparse
