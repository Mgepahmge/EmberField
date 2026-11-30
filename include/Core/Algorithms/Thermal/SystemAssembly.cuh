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
     * @brief 验证两个热矩阵可以按槽位组合。
     *
     * @details
     * 先比较行数和有效条目数。之后用设备算子逐项比较行偏移和列索引，并在读取状态时同步验证。模式一致时，同一槽位的空间系数和热容量系数描述相同全局坐标。
     *
     * 调用方负责在进入前验证两矩阵各自的规范性和设备归属。通过本检查后可以复用 CSR 结构完成后向欧拉组合。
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
     * @brief 在相同的稀疏结构上形成后向欧拉左端。
     *
     * @details
     * 逐槽将热容量系数除以时间步长，再与对应的空间系数相加。工作矩阵随后保存缩放热容量，可用来计算前一步温度对新右端的贡献。
     *
     * 该操作复用容量和系统矩阵的数值存储。设备状态在返回前验证；发生数值错误时，两个写入目标可能已被修改，调用方应弃用本次候选。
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
     * @brief 在保持 CSR 模式的前提下施加规定温度。
     *
     * @details
     * 受约束行写入单位方程，右端取规定温度。自由行把与受约束列相乘的已知项移到右端，并把这些列的系数置零。其余系数原样写入目标矩阵。
     *
     * 输入模型和右端维持未消元状态，可用于热量平衡。目标矩阵及向量须由调用者准备。操作完成后同步检查状态，失败时弃用已写入的候选。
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
