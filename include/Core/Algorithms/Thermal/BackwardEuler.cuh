/**
 * @file include/Core/Algorithms/Thermal/BackwardEuler.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 从已接受历史构造后向 Euler 右端并消元。
 *
 * @details 借用绑定 M/dt 的矩阵乘法及固定未消元
 * CSR，先生成历史载荷并叠加当前外载，再应用本步规定温度。工作区和状态检查函数均由调用方提供。
 */
#pragma once
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <Core/DataStructure/Storage/Vector.cuh>
#include <Core/Operators/Sparse/System.cuh>
#include <concepts>
#include <functional>

namespace emberfield::algorithms::thermal {
    /*!
     * @brief 组装未施加规定温度的后向 Euler 右端。
     *
     * @details 把上一接受温度的历史贡献与候选终点的全局载荷合并。
     *
     * @par 离散方程与输入时刻
     * 将瞬态热传导的半离散方程 M*dT/dt+K*T=f 在候选终点离散，令 dt 为实际步长。
     * M 是一致热容量矩阵，K 包含导热与对流矩阵，f 包含体源、外向通量及环境温度载荷。
     * M/dt 必须使用同一个实际步长构造，事件分割产生短步时也应采用该短步的长度。
     * 本入口通过 massOperation 借用已经准备的乘法资源，内部没有重新缩放容量的步骤。
     *
     * @par 执行顺序与同步
     * 1. 使用 previous 作为 SpMV 输入，直接覆盖 rhs 中的历史贡献。
     * 2. 读取 load 与当前 rhs，逐自由度进行原地加法，由设备状态字记录不可表示的结果。
     * 3. 调用 verify 完成调用者定义的检查。实际同步行为取决于此回调的契约。
     *    检查成功后 rhs 可作为完整方程的右端或下一阶段消元的输入。
     *
     * @tparam Operations 提供设备矩阵向量乘法的借用类型。
     * @tparam Verify 可调用的设备状态检查类型。
     * @param[in,out] massOperation 已绑定缩放容量矩阵的运算接口。
     * @param[in] load 当前外载。
     * @param[in] previous 上一已接受的温度。
     * @param[out] rhs 接收历史乘积和叠加外载后的完整右端。
     * @param[in,out] flag 已清零的可写设备状态字。
     * @param[in,out] verify 检查状态的同步动作。
     * @pre 向量维数与设备一致，rhs 与输入存储独立。
     * @note 运算或状态检查失败时，rhs 可能已部分写入。
     *
     * @code{.cpp}
     * auto verify = [&status] {
     *     status.verify();
     * };
     * assembleBackwardEulerRhs(massOperation, load, previous, rhs, status.data(), verify);
     * @endcode
     */
    template <class Operations, class Verify>
        requires std::invocable<Verify&> && requires(Operations& op, const Vector<double>& x, Vector<double>& y) {
            { op.multiply(x, y) } -> std::same_as<void>;
        }
    void assembleBackwardEulerRhs(Operations& massOperation, const Vector<double>& load, const Vector<double>& previous,
                                  Vector<double>& rhs, int* flag, Verify& verify) {
        massOperation.multiply(previous, rhs);
        operators::system::addLoad(rhs.size(), load.deviceData(), rhs.deviceData(), flag);
        std::invoke(verify);
    }

    /*!
     * @brief 构造适用于已消元后向 Euler 矩阵的本步右端。
     *
     * @details 使用同一未消元系统的历史项和本步规定温度建立求解右端。
     *
     * @par 固定约束布局下的重复组装
     * 设自由自由度集合为 F，规定温度自由度集合为 D。原方程的自由行可写成
     * A_FF*T_F + A_FD*g_D = b_F，消元后右端为 b_F-A_FD*g_D。
     * 即使相邻时间步的掩码相同，g_D 与 b_F 仍可随时间改变。
     * 因此右端校正每步使用完整的 original，保留其中连接自由列和规定列的系数。
     * 已经消元的矩阵中这些系数为零，无法提供此项历史及边界校正所需的信息。
     *
     * @par 数据流与失败路径
     * 先形成 history，第一次验证成功后才进入第二阶段。设备消元逐行计算：
     * - mask[i] 非零时，rhs[i] 直接写入 prescribed[i]。
     * - 自由行遍历原 CSR 行，将所有规定列的系数乘对应规定温度后从 history[i] 扣除。
     * - 矩阵输出为空指针，故计算只写目标向量及状态字。
     * 最后再次调用 verify，正常返回的 rhs 与相同掩码预先消元的左端相配。
     * history 与 rhs 独立存储，使未消元的载荷仍可供调用者读取。
     *
     * @tparam Operations 只借用(M/dt)计划的乘法接口。
     * @tparam Verify 不拥有状态的同步检查动作。
     * @param[in] original 未消元A0。
     * @param[in] massOperation 已绑定M/dt的原语。
     * @param[in] load 本步载荷。
     * @param[in] previous 已接受历史。
     * @param[in] mask 设备约束掩码。
     * @param[in] prescribed 设备完整规定值。
     * @param[out] history 保存历史乘积和叠加外载的设备工作向量。
     * @param[out] rhs 接收消元后右端的设备向量。
     * @param[in,out] flag 由调用者清零、由设备原语写入的状态字。
     * @param[in] verify 同步检查flag，数值错误抛overflow_error。
     * @pre 规范同形同设备，输出互不交叠且与输入不交叠，mask/g长n；本函数不分配存储。
     * @note 失败不发布输出，scratch可部分修改。
     * @code{.cpp}
     * backwardEulerRhs(a, op, f, old, mask, g, history, rhs, flag, verify);
     * @endcode
     */
    template <class Operations, class Verify>
        requires std::invocable<Verify&> && requires(Operations& op, const Vector<double>& x, Vector<double>& y) {
            { op.multiply(x, y) } -> std::same_as<void>;
        }
    void backwardEulerRhs(const CsrMatrix<double, std::int64_t>& original, Operations& massOperation,
                          const Vector<double>& load, const Vector<double>& previous, const unsigned char* mask,
                          const double* prescribed, Vector<double>& history, Vector<double>& rhs, int* flag,
                          Verify& verify) {
        assembleBackwardEulerRhs(massOperation, load, previous, history, flag, verify);
        operators::system::eliminate(previous.size(), original.rowOffsets().deviceData(),
                                     original.columnIndices().deviceData(), original.deviceValues(),
                                     history.deviceData(), mask, prescribed, nullptr, rhs.deviceData(), flag);
        std::invoke(verify);
    }
} // namespace emberfield::algorithms::thermal
