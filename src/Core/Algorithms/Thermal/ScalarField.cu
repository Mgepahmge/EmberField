/**
 * @file src/Core/Algorithms/Thermal/ScalarField.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 读取算例标量场及表达式在指定时刻的取值。
 *
 * @details 常物性或稳态路径读取折叠常量。瞬态路径调用共享解释器，并将失败转为主机异常。
 */
#include <Core/Algorithms/Thermal/ScalarField.cuh>
#include <Core/Operators/Expression/Evaluate.cuh>
#include <cmath>
#include <stdexcept>
#include <string>

namespace emberfield::problem {
    double evaluate(const ScalarField& field) {
        if (const auto value = scalarConstant(field); value && std::isfinite(*value)) {
            return *value;
        }
        throw std::invalid_argument("无时间求值只接受有限全域常量");
    }

    double evaluate(const ScalarField& field, double time) {
        if (!std::isfinite(time)) {
            throw std::invalid_argument("求值时间必须有限");
        }
        if (scalarConstant(field)) {
            return evaluate(field);
        }
        const auto& program = std::get<expression::PreparedFunction>(field).program();
        const auto result = expression::evaluate(
            {program.instructions.data(), program.segments.data(), program.segments.size(), program.fallback}, time);
        if (result.status != expression::Status::ok) {
            throw std::domain_error(result.status == expression::Status::nonFinite ? "时间表达式产生非有限结果"
                                                                                   : "时间表达式求值失败");
        }
        return result.value;
    }

    double sampleTimeField(const ScalarField& field, double time, std::string_view id, std::string_view parameter,
                           bool nonnegative) {
        try {
            const double value = evaluate(field, time);
            if (nonnegative && value < 0) {
                throw std::domain_error("物理值必须非负");
            }
            return value;
        }
        catch (const std::domain_error& error) {
            throw std::domain_error("工况 " + std::string(id) + "/" + std::string(parameter) +
                                    " 在 t=" + std::to_string(time) + " s: " + error.what());
        }
    }
} // namespace emberfield::problem
