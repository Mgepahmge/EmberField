/** @file BackwardEuler.cuh @brief 借用固定矩阵、乘法计划及工作区构造时间步右端。 */
#pragma once
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <Core/DataStructure/Storage/Vector.cuh>
#include <Core/Operators/Sparse/System.cuh>
#include <concepts>
#include <functional>
namespace emberfield::algorithms::thermal {
    /** @brief 在原始A0上构造b=f+(M/dt)*previous，再按本步g消元。
     * @tparam Operations 只借用(M/dt)计划的乘法接口。@tparam Verify 不拥有状态的同步检查动作。
     * @param original 未消元A0。@param massOperation 已绑定M/dt的原语。@param load 本步载荷。
     * @param previous 已接受历史。@param mask 设备约束掩码。@param prescribed 设备完整规定值。
     * @param history 可写n长scratch。@param rhs 可写n长输出。@param flag 已清零设备状态。
     * @param verify 同步检查flag，数值错误抛overflow_error。
     * @pre 规范同形同设备，输出互不交叠且与输入不交叠，mask/g长n；本函数不分配存储。
     * @note 无；失败不发布输出，scratch可部分修改。
     * @code backwardEulerRhs(a,op,f,old,mask,g,history,rhs,flag,verify); @endcode */
    template <class Operations, class Verify>
        requires std::invocable<Verify&> && requires(Operations& op, const Vector<double>& x, Vector<double>& y) {
            { op.multiply(x, y) } -> std::same_as<void>;
        }
    void backwardEulerRhs(const CsrMatrix<double, std::int64_t>& original, Operations& massOperation,
                          const Vector<double>& load, const Vector<double>& previous, const unsigned char* mask,
                          const double* prescribed, Vector<double>& history, Vector<double>& rhs, int* flag,
                          Verify& verify) {
        massOperation.multiply(previous, history);
        operators::system::addLoad(previous.size(), load.deviceData(), history.deviceData(), flag);
        std::invoke(verify);
        operators::system::eliminate(previous.size(), original.rowOffsets().deviceData(),
                                     original.columnIndices().deviceData(), original.deviceValues(),
                                     history.deviceData(), mask, prescribed, nullptr, rhs.deviceData(), flag);
        std::invoke(verify);
    }
} // namespace emberfield::algorithms::thermal
