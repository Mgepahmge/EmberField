/**
 * @file include/Backend/Solver/Shared/KrylovWorkspace.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义 CG 与 BiCGStab 共用的资源所有者。
 *
 * @details 每种递推独立持有矩阵计划与所需向量，供同算法的求解器和平滑器复用。
 */
#pragma once
#include <Backend/Solver/LinearAlgebra/IterationContext.cuh>
#include <Core/Algorithms/Solver/BiCgStab.cuh>
#include <Core/Algorithms/Solver/Cg.cuh>

namespace emberfield::iteration {
    /**
     * @struct emberfield::iteration::CgResources
     * @brief 持有 Cg 递推所需的矩阵上下文与独立工作向量。
     *
     * @details context_ 持有规范 CSR 快照和运算计划。其余成员在同一 CUDA 设备上分配，
     * 各自长度等于矩阵阶数。向量初始内容由调用方或递推写入。调用前复制右端和初值，
     * 再把 rhs、x、r、z、p、product 按算法接口顺序借出。r 保存递推或重算的残差；z 保存预条件残差。p 与 product
     * 分别承载搜索方向和该方向的矩阵乘积，刷新后可复用原有分配。
     *
     * @par 所有权与复用
     * 求解器和平滑器各自持有该类型的实例，可用同一组分配顺序处理多个右端。
     * 原矩阵在构造成功后可以释放。workspace() 返回引用视图，使用须结束于所有者销毁前。
     * 构造失败时已创建的成员自动释放。同一实例上的调用须串行。
     *
     * @tparam T 系数和向量的实数精度。
     * @tparam I CSR 索引类型。
     *
     * @par 使用示例
     * 当前设备与矩阵一致，rhs 和 x 等阶且同设备，x 已初始化。observe 为同步无异常回调。
     * @code{.cpp}
     * #include <Backend/Solver/Shared/KrylovWorkspace.cuh>
     * #include <Backend/Solver/Preconditioner/Identity.cuh>
     *
     * emberfield::SolveResult<double> runCgWorkspace(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
     *     emberfield::iteration::CgResources<double, int> resources(matrix);
     *     emberfield::Identity<double> action;
     *     action.setup(resources.context_.matrix());
     *     resources.rhs_.copyDataFrom(rhs);
     *     resources.x_.copyDataFrom(x);
     *     auto operations = resources.context_.operations();
     *     auto observe = [](const emberfield::IterationInfo<double>&) noexcept {};
     *     const auto report = emberfield::algorithms::cg(
     *         10, 1e-8, 0.0, 5, operations, action, resources.workspace(), observe);
     *     x.copyDataFrom(resources.x_);
     *     return report;
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    struct CgResources {
        linalg::IterationContext<T, I> context_; //!< 矩阵快照和可复用库资源。
        Vector<T> rhs_, //!< 右端项的内部副本。
            x_; //!< 当前近似解。
        Vector<T> r_, //!< 当前残差。
            z_, //!< 预条件残差。
            p_, //!< 搜索方向。
            product_; //!< 系数矩阵作用于搜索方向的结果。

        /*!
         * @brief 建立矩阵上下文并在当前设备分配 Cg 工作向量。
         *
         * @details 先准备规范快照及运算计划，再依矩阵行数分配各向量。分配时无需提供右端或初值。
         *
         * @param[in] matrix 借用到构造返回的有限 CSR 方阵。
         * @pre 当前设备与矩阵设备一致。
         * @throws std::invalid_argument 矩阵无法规范化或规范快照包含非有限值。
         * @throws std::length_error 矩阵尺寸超出执行计划支持范围。
         * @note 数学库及内存分配异常向调用方传播。
         */
        explicit CgResources(const CsrMatrix<T, I>& matrix) :
            context_(matrix), rhs_(matrix.rowCount()), x_(matrix.rowCount()), r_(matrix.rowCount()),
            z_(matrix.rowCount()), p_(matrix.rowCount()), product_(matrix.rowCount()) {}

        /**
         * @brief 借出 Cg 递推使用的向量视图。
         * @return 引用内部向量的工作区。rhs_ 以只读引用借出，解与工作向量可写。
         * @pre 递推前调用方已填入右端及初值，同一资源上的访问串行进行。
         * @note 返回时只建立引用关系。资源销毁或被替换后视图失效。
         */
        algorithms::CgWorkspace<T> workspace() { return {rhs_, x_, r_, z_, p_, product_}; }
    };

    /**
     * @struct emberfield::iteration::BiCgStabResources
     * @brief 持有 BiCgStab 递推所需的矩阵上下文与独立工作向量。
     *
     * @details context_ 持有规范 CSR 快照和运算计划。其余成员在同一 CUDA 设备上分配，
     * 各自长度等于矩阵阶数。向量初始内容由调用方或递推写入。调用前复制右端和初值，
     * 再把 rhs、x、r、shadow、p、v、s、t、preconditionedP、preconditionedS 按算法接口顺序借出。shadow 保存影子残差。p
     * 和 s 对应两段预条件输入，preconditionedP 与 preconditionedS 分别承载对应输出，v 和 t
     * 保存这两条预条件方向的矩阵乘积。独立分配让两段更新可按 Core 所需的次序读写。
     *
     * @par 所有权与复用
     * 求解器和平滑器各自持有该类型的实例，可用同一组分配顺序处理多个右端。
     * 原矩阵在构造成功后可以释放。workspace() 返回引用视图，使用须结束于所有者销毁前。
     * 构造失败时已创建的成员自动释放。同一实例上的调用须串行。
     *
     * @tparam T 系数和向量的实数精度。
     * @tparam I CSR 索引类型。
     *
     * @par 使用示例
     * 当前设备与矩阵一致，rhs 和 x 等阶且同设备，x 已初始化。observe 为同步无异常回调。
     * @code{.cpp}
     * #include <Backend/Solver/Shared/KrylovWorkspace.cuh>
     * #include <Backend/Solver/Preconditioner/Identity.cuh>
     *
     * emberfield::SolveResult<double> runBiCgStabWorkspace(const emberfield::CsrMatrix<double>& matrix,
     *     const emberfield::Vector<double>& rhs, emberfield::Vector<double>& x) {
     *     emberfield::iteration::BiCgStabResources<double, int> resources(matrix);
     *     emberfield::Identity<double> action;
     *     action.setup(resources.context_.matrix());
     *     resources.rhs_.copyDataFrom(rhs);
     *     resources.x_.copyDataFrom(x);
     *     auto operations = resources.context_.operations();
     *     auto observe = [](const emberfield::IterationInfo<double>&) noexcept {};
     *     const auto report = emberfield::algorithms::biCgStab(
     *         10, 1e-8, 0.0, 5, operations, action, resources.workspace(), observe);
     *     x.copyDataFrom(resources.x_);
     *     return report;
     * }
     * @endcode
     */
    template <linalg::Scalar T, CsrIndex I>
    struct BiCgStabResources {
        linalg::IterationContext<T, I> context_; //!< 系数矩阵及持久化执行上下文。
        Vector<T> rhs_, //!< 右端项的内部副本。
            x_; //!< 当前近似解。
        Vector<T> r_, //!< 当前残差。
            shadow_, //!< 影子残差。
            p_, //!< 当前搜索方向。
            v_, //!< 预条件方向的矩阵乘积。
            s_, //!< 第一段更新后得到的中间残差。
            t_; //!< 预条件中间残差的矩阵乘积。
        Vector<T> preconditionedP_, //!< 经预条件的搜索方向。
            preconditionedS_; //!< 经预条件的中间残差。

        /*!
         * @brief 建立矩阵上下文并在当前设备分配 BiCgStab 工作向量。
         *
         * @details 先准备规范快照及运算计划，再依矩阵行数分配各向量。分配时无需提供右端或初值。
         *
         * @param[in] matrix 借用到构造返回的有限 CSR 方阵。
         * @pre 当前设备与矩阵设备一致。
         * @throws std::invalid_argument 矩阵无法规范化或规范快照包含非有限值。
         * @throws std::length_error 矩阵尺寸超出执行计划支持范围。
         * @note 数学库及内存分配异常向调用方传播。
         */
        explicit BiCgStabResources(const CsrMatrix<T, I>& matrix) :
            context_(matrix), rhs_(matrix.rowCount()), x_(matrix.rowCount()), r_(matrix.rowCount()),
            shadow_(matrix.rowCount()), p_(matrix.rowCount()), v_(matrix.rowCount()), s_(matrix.rowCount()),
            t_(matrix.rowCount()), preconditionedP_(matrix.rowCount()), preconditionedS_(matrix.rowCount()) {}

        /**
         * @brief 借出 BiCgStab 递推使用的向量视图。
         * @return 引用内部向量的工作区。rhs_ 以只读引用借出，解与工作向量可写。
         * @pre 递推前调用方已填入右端及初值，同一资源上的访问串行进行。
         * @note 返回时只建立引用关系。资源销毁或被替换后视图失效。
         */
        algorithms::BiCgStabWorkspace<T> workspace() {
            return {rhs_, x_, r_, shadow_, p_, v_, s_, t_, preconditionedP_, preconditionedS_};
        }
    };
} // namespace emberfield::iteration
