/**
 * @file include/Core/Operators/Sparse/LocalBlock.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 启动局部块提取、分解、近似求解的设备原语。
 *
 * @details 入口借用设备缓冲区，按矩阵行数或局部块数提交到默认流。
 * 每块使用 128 线程，核内按网格步长遍历。工作量为零时保留输出与状态。
 * 调用方组织计数、包含式扫描、填充、可选分解及应用，负责初始化共享状态并检查启动和执行结果。
 * 单精度和双精度重载使用相同的局部布局与控制流程。
 * 各入口借用的缓冲区须能由当前设备访问，容量满足参数布局，写入区与只读输入独立。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace emberfield::operators::local {
    using preconditioner::detail::BlockAction;
    /*!
     * @brief 提取各行对角倒数，并记录不适合局部预条件的行。
     *
     * @details 借用完整矩阵提取逐行倒数。仅在状态为零时使用结果。positive
     * 开启时额外要求正对角，缺失、零值或非有限倒数均置位。
     *
     * @param[in] n 全局行数。
     * @param[in] rp 原 CSR 行偏移。
     * @param[in] ci 原 CSR 列号。
     * @param[in] av 与列号同序的系数。
     * @param[in] wide 原结构是否为 64 位索引。
     * @param[out] inv 长度为 n 的倒数输出。
     * @param[in] positive 是否额外要求严格正对角。
     * @param[in,out] status 预先清零的设备状态字，错误时为 1。
     * @pre rp 与 ci 使用 wide 指定的同一索引宽度，输入为规范 CSR。
     */
    void diagonalKernel(std::size_t n, const void* rp, const void* ci, const float* av, bool wide, float* inv,
                        bool positive, int* status);
    /*!
     * @brief 双精度重载，沿用同名入口的布局及执行约定。
     * @see diagonalKernel(std::size_t, const void*, const void*, const float*, bool, float*, bool, int*)
     */
    void diagonalKernel(std::size_t n, const void* rp, const void* ci, const double* av, bool wide, double* inv,
                        bool positive, int* status);

    /*!
     * @brief 用已准备的逆对角逐点缩放局部右端。
     *
     * @details 借用经检查的逆对角逐点缩放，结果仍可能在失败批中写入。调用者读取状态后决定是否消费。
     *
     * @param[in] n 分量数。
     * @param[in] inv 已验证的逆对角。
     * @param[in] rhs 输入右端项。
     * @param[out] out 长度为 n 的结果。
     * @param[in,out] status 预先清零的设备状态字。
     */
    void scaleKernel(std::size_t n, const float* inv, const float* rhs, float* out, int* status);
    /*!
     * @brief 双精度重载，沿用同名入口的布局及执行约定。
     * @see scaleKernel(std::size_t, const float*, const float*, float*, int*)
     */
    void scaleKernel(std::size_t n, const double* inv, const double* rhs, double* out, int* status);

    /*!
     * @brief 在规范 CSR 中逐项检查显式系数的转置值。
     *
     * @details 按合法且有序的 CSR 查找转置项，显式零与缺失转置槽等价。检查范围涵盖完整矩阵，供 SSOR 或 Cholesky
     * 准备使用。
     *
     * @param[in] n 全局矩阵阶数。
     * @param[in] rp 原 CSR 行偏移。
     * @param[in] ci 原 CSR 列号。
     * @param[in] av 原 CSR 系数。
     * @param[in] wide 原结构是否为 64 位索引。
     * @param[in,out] status 预先清零的设备状态，不对称时置为 1。
     * @pre 列号在各行内严格递增，供设备二分查找转置项。
     */
    void symmetryKernel(std::size_t n, const void* rp, const void* ci, const float* av, bool wide, int* status);
    /*!
     * @brief 双精度重载，沿用同名入口的布局及执行约定。
     * @see symmetryKernel(std::size_t, const void*, const void*, const float*, bool, int*)
     */
    void symmetryKernel(std::size_t n, const void* rp, const void* ci, const double* av, bool wide, int* status);

    /*!
     * @brief 统计每个全局行在其连续块内保留的条目数。
     *
     * @details 逐行统计列号仍落在本块区间内的存储项。第 i 行的计数写入 counts[i+1]，非空分块的首槽置零。
     *
     * @par 计数结果如何成为 CSR
     * 若三行在各自块内分别保留 2、1、1 项，本入口写出 {0,2,1,1}。
     * 上层包含式扫描后得到 {0,2,3,4}，末项决定要分配的列和值数组长度。
     * 扫描的输入与输出可按扫描原语的契约完全同址。后续填充借用这些边界，
     * 并保持全局矩阵的行列结构与计数时一致。
     *
     * @param[in] q 局部块数。
     * @param[in] blocks 长度为 q+1 的连续块边界，首末值为 0 和 n。
     * @param[in] rp 原 CSR 行偏移。
     * @param[in] ci 原 CSR 列号。
     * @param[in] wide 原结构是否为 64 位索引。
     * @param[out] counts 长度为 n+1 的设备计数数组。
     * @pre blocks 严格递增且覆盖全部行，counts 可容纳行数加一项。
     */
    void countKernel(std::size_t q, const std::size_t* blocks, const void* rp, const void* ci, bool wide,
                     std::size_t* counts);

    /*!
     * @brief 按扫描偏移复制块内条目，并把列号换成块内编号。
     *
     * @details 填充过程沿用原 CSR 的行内遍历顺序，按扫描结果写入调用者提供的列号和数值缓冲。
     *
     * @par 索引空间
     * 对块区间 [begin,end)，只将列号也落在该区间内的系数写入本地 CSR，
     * 其中行偏移仍按全局行索引，列号存为原列号减 begin。
     * 例如第一个全局行号为 12 的块中，原列号 14 将存为 2。
     * 组装局部矩阵时过滤掉的块外项仍保存在原矩阵中，外层用完整矩阵计算残差。
     *
     * @param[in] q 块数。
     * @param[in] blocks 连续块边界。
     * @param[in] rp 原 CSR 行偏移。
     * @param[in] ci 原 CSR 列号。
     * @param[in] av 原 CSR 数值。
     * @param[in] wide 原结构是否为 64 位索引。
     * @param[in] localRp 由 countKernel 计数经包含式扫描得到的局部行偏移。
     * @param[out] localCi 局部列下标输出。
     * @param[out] localAv 与局部列同序的系数输出。
     * @pre localRp 由当前矩阵与分块的计数结果扫描得到。
     */
    void fillKernel(std::size_t q, const std::size_t* blocks, const void* rp, const void* ci, const float* av,
                    bool wide, const std::size_t* localRp, std::size_t* localCi, float* localAv);
    /*!
     * @brief 双精度重载，沿用同名入口的布局及执行约定。
     * @see fillKernel(std::size_t, const std::size_t*, const void*, const void*, const float*, bool, const
     * std::size_t*, std::size_t*, float*)
     */
    void fillKernel(std::size_t q, const std::size_t* blocks, const void* rp, const void* ci, const double* av,
                    bool wide, const std::size_t* localRp, std::size_t* localCi, double* localAv);

    /*!
     * @brief 逐块构造稠密、行主序的 Cholesky 下三角因子。
     *
     * @details 可选的 Cholesky 准备阶段从已提取的局部 CSR 生成各块因子。
     *
     * @par 因子布局和有效期
     * 第 b 块阶数为 blocks[b+1]-blocks[b]，其因子从 fp[b] 开始占一个完整的平方区间。
     * 核先清零该区间，再拷入块内 CSR 的下三角，按列构造 L，使局部块可用 L 和其转置求解。
     * 非正或非有限主元、非有限因子元素都会记录失败。状态检查通过后，
     * 调用方可按同一块划分对多个右端复用因子。
     *
     * @param[in] q 块数。
     * @param[in] blocks 全局连续行块边界。
     * @param[in] fp 各块稠密因子在输出中的偏移。
     * @param[in] rp 按全局行组织的局部 CSR 偏移。
     * @param[in] ci 块内列号。
     * @param[in] av 与 ci 同序的块内数值。
     * @param[out] factor 各块的稠密下三角因子缓冲区。
     * @param[in,out] status 预先清零的设备状态，失败时置为 1。
     * @pre 各块稠密因子区间互异，每段至少容纳相应块阶数的平方项。
     */
    void factorKernel(std::size_t q, const std::size_t* blocks, const std::size_t* fp, const std::size_t* rp,
                      const std::size_t* ci, const float* av, float* factor, int* status);
    /*!
     * @brief 双精度重载，沿用同名入口的布局及执行约定。
     * @see factorKernel(std::size_t, const std::size_t*, const std::size_t*, const std::size_t*, const std::size_t*,
     * const float*, float*, int*)
     */
    void factorKernel(std::size_t q, const std::size_t* blocks, const std::size_t* fp, const std::size_t* rp,
                      const std::size_t* ci, const double* av, double* factor, int* status);

    /*!
     * @brief 按块并行应用 Cholesky、SSOR 或有向 SOR 的局部近似逆。
     *
     * @details 每次调用从零开始构造局部解。各块独立执行，块间耦合由调用者计算完整残差时处理。
     *
     * @par 按动作提供工作区
     * - 正反向 SOR 需要局部 CSR 及逆对角。每块按给定方向串行执行 sweeps 轮，逐行使用更新后的块内值。
     * - SSOR 同样需要局部 CSR 及逆对角，借用 aux 保存正向三角解，再执行逆向三角求解与松弛系数缩放。
     * - Cholesky 借用成功准备的因子和偏移，使用 aux 保存前代结果，再回代写入 z。
     *
     * @par 结果验证
     * 上层在提交前清零共享状态字。核检查右端及最终解有限性，失败时置位，解仍可能写入。
     * 调用方必须先完成状态检查，再将 z 用作外层迭代的校正。
     *
     * @par 参数与动作的对应关系
     * 正扫和反扫使用 sweeps 控制有向扫描次数，每次扫掠按行序或逆行序更新解。
     * SSOR 先用 D+ωL 解出前代值，将其按 D 缩放，再用 D+ωU 回代，
     * 最后应用 ω(2−ω) 的缩放。Cholesky 使用准备好的因子完成 L、Lᵀ 两次三角求解。
     * sweeps 只用于有向 SOR，omega 只用于松弛路径。两个三角求解路径需要独立 aux。
     * 各块在单次调用内独立，无跨块依赖。重复调用时重新初始化 z，调用者提供本次右端。
     *
     * @param[in] q 局部块数。
     * @param[in] blocks 全局连续块边界。
     * @param[in] rp 按全局行存放的局部 CSR 偏移。
     * @param[in] ci 相对本块首行的列号。
     * @param[in] av 与列号同序的块内系数。
     * @param[in] inv 对应全局行的逆对角，供松弛路径使用。
     * @param[in] fp Cholesky 因子偏移，供该分支使用。
     * @param[in] factor 已验证的局部 Cholesky 因子。
     * @param[in] action 选择局部计算分支。
     * @param[in] omega SOR 和 SSOR 的松弛因子。
     * @param[in] sweeps 有向 SOR 的扫描轮数。
     * @param[in] rhs 设备右端。
     * @param[out] z 按全局行保存局部求解结果。
     * @param[out] aux 前代中间量缓冲，Cholesky 或 SSOR 路径写入。
     * @param[in,out] status 清零的设备状态字。
     * @pre 设备缓冲区与所选动作匹配，块区间互异，输入与输出独立。
     */
    void solveKernel(std::size_t q, const std::size_t* blocks, const std::size_t* rp, const std::size_t* ci,
                     const float* av, const float* inv, const std::size_t* fp, const float* factor, BlockAction action,
                     float omega, int sweeps, const float* rhs, float* z, float* aux, int* status);
    /*!
     * @brief 双精度重载，沿用同名入口的布局及执行约定。
     * @see solveKernel(std::size_t, const std::size_t*, const std::size_t*, const std::size_t*, const float*, const
     * float*, const std::size_t*, const float*, BlockAction, float, int, const float*, float*, float*, int*)
     */
    void solveKernel(std::size_t q, const std::size_t* blocks, const std::size_t* rp, const std::size_t* ci,
                     const double* av, const double* inv, const std::size_t* fp, const double* factor,
                     BlockAction action, double omega, int sweeps, const double* rhs, double* z, double* aux,
                     int* status);

} // namespace emberfield::operators::local
