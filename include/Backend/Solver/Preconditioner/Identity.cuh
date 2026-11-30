/**
 * @file include/Backend/Solver/Preconditioner/Identity.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供恒等预条件动作。
 *
 * @details
 * 准备阶段检查矩阵契约并记录向量维度和设备；应用阶段从输入复制到同形输出。此实现允许迭代求解器经统一多态接口运行普通无预条件算法。
 *
 * 应用仍受向量尺寸、设备和具体输出存储条件约束。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationValidation.cuh>
#include <Backend/Solver/Preconditioner/Preconditioner.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <cmath>
namespace emberfield {
    /**
     * @class emberfield::Identity
     * @brief 恒等预条件子，以同一接口支持无预条件求解。
     * @code{.cpp}
     * Identity<double> identity;
     * identity.setup(a);
     * identity.apply(b, z);
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I = int>
    class Identity final : public Preconditioner<T, I> {
    public:
        /*!
         * @brief 记录恒等预条件作用的维度与设备。
         *
         * @details
         * 先验证输入为非空方阵，再读取矩阵数值核对有限性。恒等动作仅保存长度和设备元数据，无需设备因子或对角数组。
         *
         * 调用者可以用此组件通过统一预条件接口执行普通 CG 或 BiCGStab。矩阵变化后按求解器准备顺序重新调用 setup。
         * @param[in] matrix 输入。
         * @pre 非空有限值方阵。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * identity.setup(a);
         * @endcode
         */
        void setup(const CsrMatrix<T, I>& matrix) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Identity::setup", emberfield::NvtxColor::Magenta);
            iteration::validateMatrix(matrix);
            for (const T value : linalg::detail::hostCopy(matrix.values())) {
                if (!std::isfinite(value)) {
                    throw std::invalid_argument("Nonfinite identity setup matrix");
                }
            }
            size_ = matrix.rowCount();
            device_ = matrix.rowOffsets().deviceId();
        }
        /*!
         * @brief 把输入作为恒等预条件后的输出。
         *
         * @details
         * 确认实例已准备、右端与目标长度和设备相容。执行数据复制，目标对象仍采用它原有的存储策略和地址，同一向量的别名情况由复制接口处理。
         *
         * 这是求解器的零数值变换路径，仍保留输入契约和资源传输边界。
         * @param[in] rhs 输入。
         * @param[out] x 输出。
         * @pre setup 成功，尺寸设备匹配。
         * @note 本函数无返回值。
         *
         * @code{.cpp}
         * identity.apply(b, z);
         * @endcode
         */
        void apply(const Vector<T>& rhs, Vector<T>& x) override {
            EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::Identity::apply", emberfield::NvtxColor::Magenta);
            if (!size_) {
                throw std::logic_error("Identity requires setup");
            }
            iteration::validateVectors(size_, device_, rhs, x);
            x.copyDataFrom(rhs);
        }

    private:
        std::size_t size_{}; //!< 已校验方阵的维度，零表示未初始化。
        int device_{-1}; //!< 所属设备。
    };
} // namespace emberfield
