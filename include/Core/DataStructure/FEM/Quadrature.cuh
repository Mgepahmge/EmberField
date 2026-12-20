/**
 * @file include/Core/DataStructure/FEM/Quadrature.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义参考单纯形求积规则及其访问接口。
 *
 * @details 规则将有序求积点与权重保存在参考域中，供体积分、侧积分按所需精度选择。物理映射与测度因子在后续积分阶段应用。
 */
#pragma once
#include <Core/DataStructure/Mesh/Mesh.cuh>

namespace emberfield::fem {
    class QuadratureRule;
    /*!
     * @brief 从目录取得指定单纯形族和精度要求的参考求积规则。
     *
     * @details 支持线段、三角形和四面体。请求总次数 0 或 1 时选择一次规则，
     * 三个族均只使用一个点。请求总次数 2 时分别使用 2、3、4 个点。
     * 调用者可按返回对象的 exactDegree() 读取目录保存的精度等级。
     *
     * @param[in] family 请求的参考拓扑族。
     * @param[in] degree 请求的多项式总次数，范围为 0 到 2。
     * @return 目录中进程生命周期内有效的只读规则引用。
     * @throws std::invalid_argument 拓扑族或请求精度不受支持。
     * @throws std::bad_alloc 初始化规则目录时分配失败。
     */
    [[nodiscard]] const QuadratureRule& quadratureRule(mesh::CellFamily family, unsigned degree);

    /**
     * @class emberfield::fem::QuadratureRule
     * @brief 保存参考单纯形上同序的求积点与正权重。
     *
     * @details 目录项由 quadratureRule 创建并复用。参考点按三个坐标分量保存，
     * 未使用分量为零。权重和分别等于参考线段长度 1、参考三角形面积 1/2、
     * 参考四面体体积 1/6，已计入参考域测度。
     *
     * @par 与物理积分的配合
     * 对点序 q，points()[q] 和 weights()[q] 构成一对。调用方按单元族或侧族及所需多项式精度选取规则，
     * 将点映射到物理域，在物理权重中乘入相应 Jacobian 尺度。
     * exactDegree() 返回目录登记的精度等级。借用目录项的数组可跨多次积分使用。
     *
     * @par 使用示例
     * @code{.cpp}
     * const auto& rule = quadratureRule(mesh::CellFamily::Triangle, 2);
     * const auto& points = rule.points();
     * const auto& weights = rule.weights();
     * double referenceArea = 0.0;
     * for (std::size_t q = 0; q < points.size(); ++q) {
     *     referenceArea += weights[q];
     * }
     * // 常数 1 在参考三角形上的积分为 0.5。
     * @endcode
     */
    class QuadratureRule {
    public:
        /*!
         * @brief 读取规则适用的参考拓扑族。
         * @return 目录记录的拓扑族。
         */
        [[nodiscard]] mesh::CellFamily family() const noexcept { return family_; }

        /*!
         * @brief 读取目录标记的多项式精度等级。
         * @return 规则的总次数精度等级，取 1 或 2。
         */
        [[nodiscard]] unsigned exactDegree() const noexcept { return exactDegree_; }

        /*!
         * @brief 借用有序参考求积点。
         * @return 与权重同序的只读点数组。
         */
        [[nodiscard]] const auto& points() const noexcept { return points_; }

        /*!
         * @brief 借用含参考域测度的正权重。
         * @return 与求积点同序的只读权重数组。
         */
        [[nodiscard]] const auto& weights() const noexcept { return weights_; }

    private:
        /*!
         * @brief 接管目录提供的参考点和权重数组。
         * @param[in] family 规则适用的参考拓扑族。
         * @param[in] degree 目录登记的多项式精度等级。
         * @param[in] points 有序参考点。
         * @param[in] weights 与参考点一一对应的正权重。
         * @pre 点和权重满足该参考族的布局，两个数组等长。
         */
        QuadratureRule(mesh::CellFamily family, unsigned degree, std::vector<std::array<double, 3>> points,
                       std::vector<double> weights) :
            family_(family), exactDegree_(degree), points_(std::move(points)), weights_(std::move(weights)) {}

        friend const QuadratureRule& quadratureRule(mesh::CellFamily family, unsigned degree);
        mesh::CellFamily family_; //!< 参考域族。
        unsigned exactDegree_; //!< 实际多项式精确度。
        std::vector<std::array<double, 3>> points_; //!< 参考坐标。
        std::vector<double> weights_; //!< 含参考测度的权重。
    };
} // namespace emberfield::fem
