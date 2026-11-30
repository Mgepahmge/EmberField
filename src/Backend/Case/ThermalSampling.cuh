/**
 * @file src/Backend/Case/ThermalSampling.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供局部热物性与截面因子的取值入口。
 *
 * @details 辅助函数从已准备模型读取截面尺度及材料容量并检查数值条件，供 CPU、GPU 准备接口使用统一的物理尺度。
 */
#pragma once
#include <Backend/Case/Preparation.cuh>
#include <cmath>
namespace emberfield::problem::detail {
    /*!
     * @brief 读取唯一厚度因子。
     * @param[in] p 联合对象。
     * @pre 已准备。
     * @return 二维米制厚度或三维1。
     * @code{.cpp}
     * auto s = thermalSectionScale(p);
     * @endcode
     */
    inline double thermalSectionScale(const PreparedThermalCase& p) {
        const auto& a = p.bound()->data().definition_.analysis_;
        return a.space_ == SpaceModel::Planar2d ? a.thickness_.value() : 1;
    }
    /*!
     * @brief 读取材料有效体热容。
     * @param[in] m 已验证材料。
     * @param[in] cell 单元。
     * @pre 热容形式合法。
     * @return 正有限cV；乘积范围失败EvaluationError。
     * @code{.cpp}
     * auto c = thermalCapacity(material, cell);
     * @endcode
     */
    inline double thermalCapacity(const Material& m, mesh::CellRef cell) {
        const long double value = m.volumetricHeatCapacity_
            ? evaluate(*m.volumetricHeatCapacity_)
            : static_cast<long double>(evaluate(m.density_.value())) * evaluate(m.specificHeat_.value());
        const double result = static_cast<double>(value);
        if (!std::isfinite(result) || result <= 0) {
            throw fem::EvaluationError(result == 0 ? fem::EvaluationCode::NumericalUnderflow
                                                   : fem::EvaluationCode::NumericalOverflow,
                                       fem::EvaluationStage::Element, "材料 " + m.id_ + " 的体热容不可表示", cell);
        }
        return result;
    }
} // namespace emberfield::problem::detail
