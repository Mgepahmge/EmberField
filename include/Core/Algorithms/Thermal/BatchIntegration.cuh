/**
 * @file include/Core/Algorithms/Thermal/BatchIntegration.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 组织热积分设备批次与体源逐项累加。
 *
 * @details
 * 核函数读取上传的样本与驻留积分数组，结果写入由上层拥有的设备批。体源流程保持单元内来源顺序，用借入的积分和相加动作累积结果，按实体返回错误状态供上层定位。
 */
#pragma once
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <functional>
#include <span>
#include <type_traits>
#include <vector>

namespace emberfield::algorithms::thermal {
    /*!
     * @brief 在借入的积分表上计算一批热单元贡献。
     *
     * @details
     * 把本次的系数、环境温度和厚度或截面尺度上传为临时缓冲，按 op 类型运行积分
     * kernel。几何、权重与基值从驻留的数据表读取； 矩阵及载荷输出由调用方按本项需要提供。
     *
     * 返回前同步回读每个实体的状态。状态非零时输出批次不能提交；调用层可按实体下标构造带母元/侧位置的诊断。
     * @param[in] count 批实体数。
     * @param[in] dofs 每实体局部自由度数。
     * @param[in] points 每实体积分点数。
     * @param[in] dimension 几何维数。
     * @param[in] operation 0 为导热，1 为容量，2 为体源，3 为外向热流，4 为对流。
     * @param[in] weights 设备积分权重。
     * @param[in] values 设备基值。
     * @param[in] gradients 设备物理梯度。
     * @param[in] coefficients 按实体再按点排列的宿主系数。
     * @param[in] ambient 对流环境温度，其他操作传空。
     * @param[in] scales 逐实体截面因子。
     * @param[out] matrices 需要矩阵时的设备输出。
     * @param[out] loads 需要载荷时的设备输出。
     * @pre 各数组匹配同一均质积分批并位于当前设备，计算所需的输出指针有效。
     * @return 与输入实体等长的主机状态，零表示成功。
     * @throws CudaError 核函数启动或状态回读失败。
     *
     * @code{.cpp}
     * const auto status = integrateDeviceBatch(count, n, q, dim, 2, w, phi, gradient, source, {}, scales, nullptr, f);
     * @endcode
     */
    std::vector<int> integrateDeviceBatch(std::size_t count, unsigned dofs, unsigned points, unsigned dimension,
                                          int operation, const double* weights, const double* values,
                                          const double* gradients, std::span<const double> coefficients,
                                          std::span<const double> ambient, std::span<const double> scales,
                                          double* matrices, double* loads);
    /*!
     * @brief 逐实体相加两组同源的局部载荷。
     *
     * @details
     * 将对应的局部条目逐项相加写到 output。设备状态逐实体记录数值范围失败，函数在读取状态后才返回。
     *
     * 该入口可用于体源分项累加；同源性和局部编号由上层确认，状态无错误时才能把输出作为下一批的累加输入。
     * @param[in] count 本批实体数。
     * @param[in] dofs 每个实体的局部向量长度。
     * @param[in] left 设备左操作数。
     * @param[in] right 设备右操作数。
     * @param[out] output 长为 count*dofs 的设备结果。
     * @pre 输入和输出属于同一个设备批，输出不覆盖调用方仍在使用的输入。
     * @return 每个实体一个主机状态码。
     * @throws CudaError 设备执行或错误状态读取失败。
     *
     * @code{.cpp}
     * const auto status = addDeviceLoads(count, dofs, previous, increment, output);
     * @endcode
     */
    std::vector<int> addDeviceLoads(std::size_t count, unsigned dofs, const double* left, const double* right,
                                    double* output);

    /*!
     * @brief 按各单元源项的定义次序累计批量体载荷。
     *
     * @details
     * 先对零系数执行积分，取得同形的初始零结果。根据各单元压缩关联的最大长度按槽遍历，槽存在时广播对应源值到该单元所有求积点，否则保留为零。每槽先积分再相加，
     * 保留各项的有限性检查以及确定的累加顺序。
     *
     * 输入映射、积分和累加动作由调用者借用，Core
     * 只创建调用期系数数组。这样静态组装与时变组装共享相同的数值步骤，调用者分别决定源值从定义还是当前快照获取。
     *
     * @tparam CellRow 从批次位置查询活动行的映射类型。
     * @tparam SourceValue 取得指定源采样值的调用对象类型。
     * @tparam Integrate 从采样系数生成设备载荷批的调用对象类型。
     * @tparam Add 合并两个同形载荷批的调用对象类型。
     * @param[in] count 批次单元数。
     * @param[in] points 每个单元的求积点数。
     * @param[in] offsets 全局活动单元到源关联的压缩偏移。
     * @param[in] indices 相应的源定义 ID。
     * @param[in] rowAt 将批次位置映射为活动单元行的函数。
     * @param[in] sourceValue 以源 ID 获取当前功率密度的函数。
     * @param[in] integrate 将成批样本变为一批局部载荷的函数。
     * @param[in] add 返回同形载荷之和的函数。
     * @pre 行和源下标有效，所借动作使用同源积分批并满足其设备契约。
     * @return 所有体源的本批局部载荷，返回类型由 integrate 决定。
     *
     * @code{.cpp}
     * auto load = integrateVolumeLoads(count, q, offsets, indices, rowAt, valueOf, integrate, add);
     * @endcode
     */
    template <class CellRow, class SourceValue, class Integrate, class Add>
        requires std::invocable<CellRow&, std::size_t> && std::invocable<SourceValue&, std::size_t> &&
        std::convertible_to<std::invoke_result_t<CellRow&, std::size_t>, std::size_t> &&
        std::convertible_to<std::invoke_result_t<SourceValue&, std::size_t>, double> &&
        requires(Integrate& integrate, Add& add, std::span<const double> samples,
                 std::invoke_result_t<Integrate&, std::span<const double>>& value) {
            { add(value, value) } -> std::same_as<decltype(integrate(samples))>;
        }
    auto integrateVolumeLoads(std::size_t count, std::size_t points, std::span<const std::size_t> offsets,
                              std::span<const std::size_t> indices, CellRow rowAt, SourceValue sourceValue,
                              Integrate integrate, Add add) {
        std::vector<double> samples(count * points, 0);
        auto sum = integrate(samples);
        std::size_t slots = 0;
        for (std::size_t cell = 0; cell < count; ++cell) {
            const std::size_t row = rowAt(cell);
            slots = std::max(slots, offsets[row + 1] - offsets[row]);
        }
        for (std::size_t slot = 0; slot < slots; ++slot) {
            std::fill(samples.begin(), samples.end(), 0);
            for (std::size_t cell = 0; cell < count; ++cell) {
                const std::size_t row = rowAt(cell);
                const auto begin = offsets[row];
                if (slot < offsets[row + 1] - begin) {
                    std::fill_n(samples.begin() + cell * points, points, sourceValue(indices[begin + slot]));
                }
            }
            auto contribution = integrate(samples);
            sum = add(sum, contribution);
        }
        return sum;
    }

} // namespace emberfield::algorithms::thermal
