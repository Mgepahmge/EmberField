/**
 * @file include/Core/Algorithms/Thermal/SystemAssembly.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 检查热系统数值并执行矩阵组合、载荷叠加和消元。
 *
 * @details 相同 CSR
 * 模式允许逐槽组合空间矩阵与缩放容量。温度约束的验证、投影和消元由相应设备操作完成，并在返回前检查状态。
 */
#pragma once
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <Core/DataStructure/Storage/Vector.cuh>
#include <span>

namespace emberfield::algorithms::thermal {
    using SystemMatrix = CsrMatrix<double, std::int64_t>;

    /*!
     * @brief 确认两份设备 CSR 的稀疏结构逐槽一致。
     *
     * @details
     * 先比较行数和存储条目数，随后在当前设备上分别比较 n+1 个行偏移及 nnz
     * 个列下标，两个原语共享临时错误标志。同步验证标志，发现结构差异时转换为 invalid_argument。
     *
     * 同一槽位对应相同的全局行列坐标是直接组合空间矩阵与容量矩阵的必要条件。复杂度
     * O(n+nnz)，无需下载完整结构或逐行建立列映射。调用者预先验证规范性、方阵和设备归属。
     *
     * @param[in] spatial 规范空间矩阵。
     * @param[in] capacity 候选热容量矩阵。
     * @pre 两个输入都是同一设备上的规范方阵。
     * @throws std::invalid_argument 行数、条目数或稀疏坐标不同。
     *
     * @code{.cpp}
     * requireMatchingPatterns(spatial, capacity);
     * @endcode
     */
    void requireMatchingPatterns(const SystemMatrix& spatial, const SystemMatrix& capacity);
    /*!
     * @brief 构造后向 Euler 左端并保存缩放热容量。
     *
     * @details
     * 对一致的 CSR 结构执行逐槽计算，先将容量系数 M_ij 除以实际时间步长 dt，保存到 scaledMass，再写
     * output_ij=spatial_ij+scaledMass_ij。spatial 保持只读，两个目标矩阵已具有相同的行列结构。
     *
     * 结果分别供历史项 SpMV 和线性求解使用，复杂度
     * O(nnz)。本入口创建临时设备错误标志并同步检查；非有限结果或非零容量除法后消失将使候选失败。调用方再次改变 dt
     * 时须从原始容量恢复缩放矩阵。
     *
     * @par 左端与历史项的共享结构
     * 空间矩阵 K 和容量矩阵 M 均采用同一规范 CSR 模式时，每个存储槽代表相同的坐标。
     * 后向 Euler 系统的左端为 A0=K+M/dt，右端中的历史项则为 (M/dt)*T_old。
     * 本入口一次逐槽操作同时生成这两个后续计算需要的数值数组。
     * 输出结构应由调用者提前准备，函数不检查各槽坐标，依赖 requireMatchingPatterns
     * 或已经建立的模式一致性契约。
     *
     * @par 执行与复用条件
     * 逐项读取原始容量并除以 dt，写回 scaledMass，然后与空间值相加，写入 output。
     * 设备状态检查捕获非有限缩放、非有限相加和非零容量缩放后变零的情况。
     * 调用者需保留原始 M，以便下一次 dt 变化时从它重新构造缩放值。
     * 如果空间系数和 dt 保持相同，可由上层复用已有结果。后续规定温度消元应使用 A0
     * 并写入独立矩阵，保留原始 A0 的约束列供每步右端消元。
     *
     * @param[in] spatial 已验证的空间矩阵。
     * @param[in] dt 有限且严格为正的实际步长。
     * @param[in,out] scaledMass 进入时保存原始容量矩阵，成功后保存容量矩阵除以 dt。
     * @param[out] output 接收空间矩阵与缩放容量之和的预分配矩阵。
     * @pre 三个矩阵的设备和 CSR 结构一致，数值缓冲区相互独立。
     * @throws std::overflow_error 缩放或加和结果非有限，或非零容量下溢为零。
     *
     * @code{.cpp}
     * requireMatchingPatterns(spatial, scaledMass);
     * assembleBackwardEulerMatrix(spatial, dt, scaledMass, output);
     * @endcode
     */
    void assembleBackwardEulerMatrix(const SystemMatrix& spatial, double dt, SystemMatrix& scaledMass,
                                     SystemMatrix& output);
    /*!
     * @brief 在既有 CSR 模式中执行对称规定温度消元。
     *
     * @details
     * 受约束行写单位对角，其余槽置零，右端写规定温度。自由行保留自由列系数，将约束列置零，同时把原始 A_ij*g_j
     * 从原始右端减去。因而对称输入在消元后仍保持数学上的对称结构。
     *
     * 输入矩阵和右端继续保存完整离散方程，可用于计算规定温度反力。输出沿用输入稀疏结构，不删除显式零槽。复杂度
     * O(n+nnz)，临时设备状态同步验证，数值失败时目标可能已部分修改。
     *
     * @par 消元的分块表达
     * 按照自由和约束自由度重排列方程，原来的自由行是 A_FF*x_F+A_FD*g_D=b_F。
     * 消元后的自由行变为 A_FF*x_F=b_F-A_FD*g_D，约束行要求 x_D=g_D。
     * 这一处理保留 A_FF，清零两个交叉块，并将约束块写为单位矩阵。
     * 对于对称原始矩阵，清零两个交叉块使消元后仍满足对称性。
     *
     * @par CSR 遍历与数值写回
     * 设备原语按原始行偏移读取每行的列号和值。若该行受约束，则对角槽写一，
     * 非对角槽写零，并令目标右端为规定温度。若该行为自由行，则遍历原始系数，
     * 按列掩码选择保留值或写零，同时计算规定温度对原始右端的校正。
     * 全对角槽是单位约束行能够写入现有结构的前提。
     * 每行使用同一输入掩码，输出保留全部原始行偏移和列索引。
     * 状态验证成功后才具有完整有效的矩阵和右端候选。
     *
     * @param[in] original 未消元的规范方阵，包含全部对角槽位。
     * @param[in] rhs 未消元的右端。
     * @param[in] mask 设备约束掩码，每自由度一字节，非零表示受约束。
     * @param[in] prescribed 按全局自由度索引的设备规定值数组。
     * @param[out] matrix 接收消元后数值，CSR 模式与原矩阵相同。
     * @param[out] output 接收消元后的右端。
     * @pre 所有缓冲区均属于当前设备，输入输出彼此独立，掩码和规定值至少覆盖方阵行数。
     * @throws std::overflow_error 消元产生非有限校正或右端。
     *
     * @code{.cpp}
     * eliminateDirichlet(original, rhs, mask, prescribed, matrix, output);
     * @endcode
     */
    void eliminateDirichlet(const SystemMatrix& original, const Vector<double>& rhs, const unsigned char* mask,
                            const double* prescribed, SystemMatrix& matrix, Vector<double>& output);
    /*!
     * @brief 验证热系统使用的规范设备 CSR。
     *
     * @details
     * 要求输入为非空方阵，且偏移、列号和数值缓冲区位于可用的同一设备。设备检查确认矩阵行内顺序和对角槽，并检查系数有限性。
     *
     * 验证成功后可将矩阵交给同结构组合或消元操作。输入结构和数值由调用者保持稳定。
     *
     * @par 稀疏结构及设备验证
     * 首先要求矩阵行数非零且与列数相等。随后以行偏移的设备编号为参考，
     * 通过 device::require 核对偏移、列及数值存储。设备原语扫描规范 CSR 的每行：
     * 要求列索引严格升序且每行具有对角槽，并检查数值有限。
     * 行偏移及列索引范围由 CSR 存储层保证。
     * 显式零系数可保留在规范结构中，对角槽存在也不意味着对角系数必须为正。
     * 同步检查设备标志后，将结构及数值校验错误转换为 invalid_argument。
     * 矩阵输入保持只读，临时检查状态由入口管理。
     *
     * @param[in] matrix 待核对的热系统矩阵。
     * @throws std::invalid_argument 形状、设备、CSR 结构、对角槽或系数不满足系统要求。
     *
     * @code{.cpp}
     * validateSystemInput(spatial);
     * @endcode
     */
    void validateSystemInput(const SystemMatrix& matrix);
    /*!
     * @brief 验证热系统向量的设备、长度和数值范围。
     *
     * @details 先将实际维数与接口所需长度比较，再核对设备全局存储，并用设备规约检查所有向量分量的有限性。
     *
     * 可用来校验将要组合的右端或载荷。验证期间不写入向量，后续调用依赖其数据和设备状态保持有效。
     *
     * @param[in] vector 待核对的输入向量。
     * @param[in] size 调用方要求的元素数。
     * @param[in] device 调用方要求的 CUDA 设备编号。
     * @throws std::invalid_argument 向量维数或设备不相容，或含非有限值。
     *
     * @code{.cpp}
     * validateSystemInput(load, spatial.rowCount(), spatial.rowOffsets().deviceId());
     * @endcode
     */
    void validateSystemInput(const Vector<double>& vector, std::size_t size, int device);
    /*!
     * @brief 核对温度向量的物理范围与规定值。
     *
     * @details
     * 验证非空向量、设备内存与约束数组，并检查规定 DOF 严格递增且每项为有限非负 K
     * 值。设备端随后检查全场温度及约束处的值是否匹配。
     *
     * 此入口只读取温度，不进行投影或修改。由 Kernel 写入的数值标志同步回读，作为调用约束异常传播。
     *
     * 设备校验使用主机约束编号和值的临时副本，同步检查标志后返回。历史温度全场要求有限且不低于 0
     * K，规定位置由设备检查与对应温度精确相等。空约束仅检查全场范围。
     *
     * @param[in] x 与约束布局相容的设备节点温度向量。
     * @param[in] dofs 主机上的全局约束自由度，严格递增。
     * @param[in] values 与 dofs 同序、等长的规定温度，单位为 K。
     * @throws std::invalid_argument 向量无效，或温度范围、索引和约束值不符合要求。
     *
     * @code{.cpp}
     * validateTemperatureState(previous, dofs, previousValues);
     * @endcode
     * @note 本函数无返回值。
     */
    void validateTemperatureState(const Vector<double>& x, std::span<const std::uint64_t> dofs,
                                  std::span<const double> values);
    /*!
     * @brief 复制温度场并覆盖规定自由度。
     *
     * @details
     * 先检查原温度场的有限性与非负性，再确认约束有序唯一，值和编号长度一致。将原向量复制后，仅在设备上更新受约束的位置。
     *
     * 空约束也为调用方提供独立副本。该操作只得到符合本步规定值的状态，物理历史由会话决定何时接受。
     *
     * 先校验原始温度的全场范围，再验证目标规定值布局。原始温度可以在规定位置与目标值不同。返回副本拥有独立存储，非空约束路径在覆盖指定节点后同步默认流。该步骤可准备下一步的候选场，历史温度的接受由调用方管理。
     *
     * @param[in] x 原始设备节点温度，元素有限且非负。
     * @param[in] dofs 主机上的全局约束自由度，严格递增。
     * @param[in] values 与 dofs 同序、等长的规定温度，单位为 K。
     * @return 拥有独立设备存储的投影温度。
     * @throws std::invalid_argument 初始温度或约束数组违反范围和布局要求。
     *
     * @code{.cpp}
     * const auto projected = projectTemperatureState(candidate, dofs, prescribed);
     * @endcode
     */
    Vector<double> projectTemperatureState(const Vector<double>& x, std::span<const std::uint64_t> dofs,
                                           std::span<const double> values);
} // namespace emberfield::algorithms::thermal
