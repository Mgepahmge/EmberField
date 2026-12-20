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
     * @brief 读取在算例加载时已解析并折叠的材料常量，或直接读取内存常量。
     *
     * @details 复用 materialConstant，直接读取内存常量或已折叠的默认公式。调用之前已完成
     * 物理范围校验和材料分派。异常表示调用点破坏了常物性路径的输入约定。
     *
     * @param[in] field 当前分析使用的导热系数、质量比热或体积热容。
     * @pre 定义及物理范围已通过校验，字段具有全域常量。
     * @return 供组装或后处理使用的数值，单位与字段一致。
     * @throws std::logic_error 字段无法提供全域常量。
     */
    inline double requireMaterialConstant(const MaterialField& field) {
        if (const auto value = materialConstant(field)) {
            return *value;
        }
        throw std::logic_error("常物性求解收到温度相关材料参数");
    }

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
     * @brief 从常物性材料计算有效体积热容。
     *
     * @details 优先读取直接给定的体积热容。采用密度和质量比热形式时读取两个常量，
     * 以 long double 计算乘积，再转换为积分和后处理使用的 double。最终检查转换后的数值
     * 是否有限且严格为正。
     *
     * @param[in] m 已校验的材料，须提供一种完整的热容表示。
     * @param[in] cell 本次取值对应的活动单元，用于定位数值错误。
     * @pre 调用来自已准备的常物性瞬态路径。
     * @return 有限且严格为正的体积热容，单位 J/(m³·K)。
     * @throws std::logic_error 所用热容参数无法提供全域常量。
     * @throws fem::EvaluationError 结果转换为 double 后为零、非有限或非正。
     * @code{.cpp}
     * auto c = thermalCapacity(material, cell);
     * @endcode
     */
    inline double thermalCapacity(const Material& m, mesh::CellRef cell) {
        const long double value = m.volumetricHeatCapacity_
            ? requireMaterialConstant(*m.volumetricHeatCapacity_)
            : static_cast<long double>(evaluate(m.density_.value())) * requireMaterialConstant(m.specificHeat_.value());
        const double result = static_cast<double>(value);
        if (!std::isfinite(result) || result <= 0) {
            throw fem::EvaluationError(result == 0 ? fem::EvaluationCode::NumericalUnderflow
                                                   : fem::EvaluationCode::NumericalOverflow,
                                       fem::EvaluationStage::Element, "材料 " + m.id_ + " 的体热容不可表示", cell);
        }
        return result;
    }
} // namespace emberfield::problem::detail
