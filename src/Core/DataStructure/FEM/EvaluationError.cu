/**
 * @file src/Core/DataStructure/FEM/EvaluationError.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现独立数值错误的稳定代码转换。
 *
 * @details 提供可跨计算层使用的数据表示及资源约定。
 */
#include <Core/DataStructure/FEM/EvaluationError.cuh>

namespace emberfield::fem {
    const char* evaluationCodeName(EvaluationCode code) noexcept {
        switch (code) {
        case EvaluationCode::CoordinateRange:
            return "COORDINATE_RANGE";
        case EvaluationCode::NonplanarCell:
            return "NONPLANAR_CELL";
        case EvaluationCode::DegenerateCell:
            return "DEGENERATE_CELL";
        case EvaluationCode::IllConditionedCell:
            return "ILL_CONDITIONED_CELL";
        case EvaluationCode::NonmanifoldTopology:
            return "NONMANIFOLD_TOPOLOGY";
        case EvaluationCode::OrientationUnresolved:
            return "ORIENTATION_UNRESOLVED";
        case EvaluationCode::InconsistentNeighbors:
            return "INCONSISTENT_NEIGHBORS";
        case EvaluationCode::NonfiniteIntegration:
            return "NONFINITE_INTEGRATION";
        case EvaluationCode::NumericalOverflow:
            return "NUMERICAL_OVERFLOW";
        case EvaluationCode::NumericalUnderflow:
            return "NUMERICAL_UNDERFLOW";
        case EvaluationCode::PreparationLimit:
            return "PREPARATION_LIMIT";
        }
        return "EVALUATION_UNKNOWN";
    }
} // namespace emberfield::fem
