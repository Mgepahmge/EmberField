/**
 * @file src/Backend/Expression/ScalarFunction.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 准备主机函数并管理设备求值资源。
 */
#include <Backend/Expression/ScalarFunction.cuh>
#include <Core/Algorithms/Expression/Compile.cuh>
#include <Core/DataStructure/Execution/DeviceChecks.cuh>
#include <Core/DataStructure/Execution/DeviceScope.cuh>

namespace emberfield {
    namespace {
        int currentExpressionDevice() {
            int device{};
            emberfield::device::check(cudaGetDevice(&device));
            return device;
        }
    } // namespace

    ScalarFunction::ScalarFunction(std::string_view argument, std::string_view fallback,
                                   std::span<const expression::SegmentDefinition> segments) :
        program_(expression::compile(argument, fallback, segments)) {}

    ScalarFunction::ScalarFunction(const expression::PreparedFunction& prepared) : program_(prepared.program()) {}

    expression::Result ScalarFunction::evaluate(double input) const noexcept {
        return expression::evaluate(
            {program_.instructions.data(), program_.segments.data(), program_.segments.size(), program_.fallback},
            input);
    }

    std::optional<double> ScalarFunction::constantValue() const noexcept {
        if (program_.segments.empty() && program_.fallback.count == 0) {
            return program_.fallback.constant;
        }
        return std::nullopt;
    }

    std::span<const double> ScalarFunction::breakpoints() const noexcept { return program_.events; }

    DeviceScalarFunction ScalarFunction::upload() const { return DeviceScalarFunction(program_); }

    DeviceScalarFunction::DeviceScalarFunction(const expression::Program& program) :
        device_(currentExpressionDevice()), instructions_(std::span{program.instructions}),
        segments_(std::span{program.segments}), fallback_(program.fallback) {}

    expression::ProgramView DeviceScalarFunction::view() const noexcept {
        return {instructions_.deviceData(), segments_.deviceData(), segments_.size(), fallback_};
    }

    void DeviceScalarFunction::evaluateBatch(const CudaBuffer<double>& input,
                                             CudaBuffer<expression::Result>& output) const {
        if (input.size() != output.size()) {
            throw std::invalid_argument("expression batch sizes do not match");
        }
        if (input.empty()) {
            return;
        }
        if (input.memoryType() != MemoryType::Global || output.memoryType() != MemoryType::Global ||
            input.deviceId() != device_ || output.deviceId() != device_) {
            throw std::invalid_argument("expression batch requires Global buffers on the program device");
        }
        linalg::detail::OperationScope scope(device_);
        operators::expression::evaluateBatch(view(), input.deviceData(), output.deviceData(), input.size());
    }
} // namespace emberfield
