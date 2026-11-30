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
     * @brief 获取稳定错误码。
     * @param[in] code 错误种类。
     * @pre 无。
     * @return 静态字符串，无分配。
     * @code
     * auto s=evaluationCodeName(code);
     * @endcode
     */
    [[nodiscard]] const char* evaluationCodeName(EvaluationCode code) noexcept;
    /**
     * @class emberfield::fem::EvaluationError
     * @brief 拥有数值失败信息，调用者不得用零贡献掩盖失败。
     * @code
     * throw EvaluationError(EvaluationCode::DegenerateCell,EvaluationStage::Geometry,"退化单元",cell);
     * @endcode
     */
    class EvaluationError : public std::runtime_error {
    public:
        /*!
         * @brief 构造失败信息。
         * @param[in] code 稳定代码。
         * @param[in] stage 阶段。
         * @param[in] message 中文说明。
         * @param[in] cell 可选母单元。
         * @param[in] localSide 可选局部侧。
         * @param[in] quadraturePoint 可选积分点。
         * @param[in] localDof 可选局部自由度。
         * @pre 上下文有实际依据。
         * @note 无返回值；分配异常传播。
         * @code
         * EvaluationError e(code,stage,"无法表示结果");
         * @endcode
         */
        EvaluationError(EvaluationCode code, EvaluationStage stage, std::string message,
                        std::optional<mesh::CellRef> cell = {}, std::optional<std::size_t> localSide = {},
                        std::optional<std::size_t> quadraturePoint = {}, std::optional<std::size_t> localDof = {}) :
            std::runtime_error(std::move(message)), code_(code), stage_(stage), cell_(cell), localSide_(localSide),
            quadraturePoint_(quadraturePoint), localDof_(localDof) {}
        /*!
         * @brief 查询稳定代码；无参数无前提。
         * @return 代码。
         * @code
         * auto c=e.code();
         * @endcode
         */
        [[nodiscard]] EvaluationCode code() const noexcept { return code_; }
        /*!
         * @brief 查询阶段；无参数无前提。
         * @return 阶段。
         * @code
         * auto s=e.stage();
         * @endcode
         */
        [[nodiscard]] EvaluationStage stage() const noexcept { return stage_; }
        /*!
         * @brief 查询单元；无参数无前提。
         * @return 可选身份。
         * @code
         * auto c=e.cell();
         * @endcode
         */
        [[nodiscard]] auto cell() const noexcept { return cell_; }
        /*!
         * @brief 查询局部侧；无参数无前提。
         * @return 可选序号。
         * @code
         * auto s=e.localSide();
         * @endcode
         */
        [[nodiscard]] auto localSide() const noexcept { return localSide_; }
        /*!
         * @brief 查询积分点；无参数无前提。
         * @return 可选序号。
         * @code
         * auto q=e.quadraturePoint();
         * @endcode
         */
        [[nodiscard]] auto quadraturePoint() const noexcept { return quadraturePoint_; }
        /*!
         * @brief 查询局部DOF；无参数无前提。
         * @return 可选序号。
         * @code
         * auto a=e.localDof();
         * @endcode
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
