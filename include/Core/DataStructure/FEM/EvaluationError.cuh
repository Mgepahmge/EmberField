/**
 * @file include/Core/DataStructure/FEM/EvaluationError.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义有限元准备和计算错误的定位信息。
 *
 * @details 错误携带阶段与分类，并可附网格单元、局部侧、求积点和条目位置。调用方可据此将数值失败归到相应模型输入。
 */
#pragma once
#include <Core/DataStructure/Mesh/FacetTopology.cuh>
#include <stdexcept>

namespace emberfield::fem {
    /**
     * @enum EvaluationCode
     * @brief 可解释的几何和数值失败种类。
     */
    enum class EvaluationCode {
        CoordinateRange, //!< 坐标超出允许范围。
        NonplanarCell, //!< 平面单元存在离面坐标。
        DegenerateCell, //!< 单元退化。
        IllConditionedCell, //!< 几何变换病态。
        NonmanifoldTopology, //!< 发现非流形拓扑。
        OrientationUnresolved, //!< 无法确定定向。
        InconsistentNeighbors, //!< 相邻单元的拓扑或定向不一致。
        NonfiniteIntegration, //!< 积分结果出现非有限数值。
        NumericalOverflow, //!< 数值运算上溢。
        NumericalUnderflow, //!< 数值运算下溢。
        PreparationLimit //!< 超过准备阶段资源限制。
    };
    /**
     * @enum EvaluationStage
     * @brief 出错的独立计算阶段。
     */
    enum class EvaluationStage {
        Geometry, //!< 几何计算。
        Integration, //!< 积分点及权重计算。
        Element //!< 局部单元计算。
    };
    /*!
     * @brief 将有限元求值错误类别映射为稳定诊断标识。
     * @param[in] code 要转换的错误分类。
     * @return 静态字符串，未知枚举值对应 EVALUATION_UNKNOWN。
     */
    [[nodiscard]] const char* evaluationCodeName(EvaluationCode code) noexcept;

    /**
     * @class emberfield::fem::EvaluationError
     * @brief 保存有限元计算失败的类别、阶段和可选定位信息。
     *
     * @details 继承 std::runtime_error，持有供人阅读的消息。分类与阶段可用于上层构造结构化诊断。
     * cell_ 可关联失败的母单元，三个可选索引分别指出局部侧、求积点或局部自由度。
     * 只填写有依据的位置，空值和索引零含义不同。捕获后可通过访问器取得独立的定位值。
     */
    class EvaluationError : public std::runtime_error {
    public:
        /*!
         * @brief 构造带阶段和可选网格位置的求值异常。
         * @param[in] code 稳定的错误类别。
         * @param[in] stage 发生失败的计算阶段。
         * @param[in] message 供人阅读的诊断消息。
         * @param[in] cell 可选母单元身份。
         * @param[in] localSide 可选的零基局部侧号。
         * @param[in] quadraturePoint 可选的零基求积点索引。
         * @param[in] localDof 可选的零基局部自由度索引。
         * @throws std::bad_alloc 保存异常消息时分配失败。
         */
        EvaluationError(EvaluationCode code, EvaluationStage stage, std::string message,
                        std::optional<mesh::CellRef> cell = {}, std::optional<std::size_t> localSide = {},
                        std::optional<std::size_t> quadraturePoint = {}, std::optional<std::size_t> localDof = {}) :
            std::runtime_error(std::move(message)), code_(code), stage_(stage), cell_(cell), localSide_(localSide),
            quadraturePoint_(quadraturePoint), localDof_(localDof) {}

        /*!
         * @brief 读取异常的错误分类。
         * @return 构造时保存的错误类别。
         */
        [[nodiscard]] EvaluationCode code() const noexcept { return code_; }

        /*!
         * @brief 读取失败的计算阶段。
         * @return 构造时保存的阶段。
         */
        [[nodiscard]] EvaluationStage stage() const noexcept { return stage_; }

        /*!
         * @brief 取得关联的母单元。
         * @return 可选的网格单元身份值。
         */
        [[nodiscard]] auto cell() const noexcept { return cell_; }

        /*!
         * @brief 取得关联的局部侧。
         * @return 有依据时返回零基局部侧号。
         */
        [[nodiscard]] auto localSide() const noexcept { return localSide_; }

        /*!
         * @brief 取得关联的求积点。
         * @return 有依据时返回零基求积点索引。
         */
        [[nodiscard]] auto quadraturePoint() const noexcept { return quadraturePoint_; }

        /*!
         * @brief 取得关联的局部自由度。
         * @return 有依据时返回零基局部自由度索引。
         */
        [[nodiscard]] auto localDof() const noexcept { return localDof_; }

    private:
        EvaluationCode code_; //!< 稳定代码。
        EvaluationStage stage_; //!< 计算阶段。
        std::optional<mesh::CellRef> cell_; //!< 母单元。
        std::optional<std::size_t> localSide_; //!< 局部侧。
        std::optional<std::size_t> quadraturePoint_; //!< 积分点。
        std::optional<std::size_t> localDof_; //!< 局部自由度。
    };
} // namespace emberfield::fem
