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
     * @brief 为一次性和复用路径计算共同的未消元后向欧拉右端。
     *
     * @details 用已绑定的 M/dt 乘法把上一接受温度映射到输出向量，再原地叠加当前外载。
     * 同步检查动作确认设备计算状态后，调用方可直接使用未消元右端，或交给约束消元。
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
     * auto verify = [&status] { status.verify(); };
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
     * @brief 借用固定计划构造并消元后向欧拉右端。
     *
     * @details 先将已绑定的缩放容量算子作用于已接受温度，再向历史工作向量叠加当前外载。
     * 在进入消元前用调用者提供的同步检查动作确认组合结果有效。
     *
     * 随后以原始矩阵将自由行上的约束列贡献移至右端，约束行使用本步规定温度。
     * 此步骤只写右端，消元后的系数矩阵由上层提前构建并复用。
     *
     * 二次检查成功后右端可进入求解。算子或检查抛出异常时，历史或右端可能已被部分写入。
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
     * @note 无；失败不发布输出，scratch可部分修改。
     * @code
     * backwardEulerRhs(a,op,f,old,mask,g,history,rhs,flag,verify);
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
