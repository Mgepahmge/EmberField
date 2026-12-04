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
     * @brief 在设备驻留积分表上生成均质批次局部热贡献。
     *
     * @details
     * 每批具有统一的积分点数、局部自由度数和几何维数。将主机系数、环境温度及截面尺度构造为临时设备缓冲，随后按
     * operation 调用对应设备积分原语。矩阵按实体连续排列，每实体 n*n 项，载荷每实体 n 项。
     *
     * 几何权重和基函数表由调用方准备并直接借用，选择的操作决定矩阵或载荷指针是否需要有效。每实体状态单独保存，调用结束前检查启动状态并回读整个状态数组。非零状态的候选结果须由上层拒绝或定位，临时上传缓冲在返回时释放。
     *
     * @par 积分表与输出布局
     * 令 e 为批内实体编号、q 为局部积分点、a 为局部基函数、k 为物理分量。
     * 权重及系数按 e*points+q 排列，基值按 (e*points+q)*dofs+a 排列，
     * 物理梯度继续在基值位置后按 dimension 个分量展开。
     * 矩阵槽按 (e*dofs+a)*dofs+b 排列，载荷槽按 e*dofs+a 排列。
     * scales 每个实体一个值，用于二维厚度和三维单位尺度。
     * operation 决定哪些表及输出参与计算，调用方保证对应缓冲容量有效。
     *
     * @par 数值状态及资源
     * 先将系数、环境值和截面尺度复制进本次临时设备缓冲，再申请每实体一个整数状态。
     * 调用 elementKernel 后检查最近 CUDA 启动状态，并将整数状态序列复制到主机。
     * 设备输出留在调用方的矩阵和载荷空间，可继续由组装或累加操作消费。
     * 状态数组保留实体顺序，数值失败的实体可由上层映射回单元或侧。
     * 状态 0 表示成功，1 表示出现非有限乘加，2 表示要求非零的矩阵贡献全部消失。
     * 设备局部矩阵和载荷的固定容量要求 dofs 不超过 4，积分表的精度及物理参数
     * 范围由调用方预先验证。导热访问梯度表，容量和自然载荷访问基值表，
     * 对流同时形成矩阵及载荷。设备乘积采用指数分解以减小中间乘积上溢的风险。
     * 设 B 为实体数、Q 为积分点数、n 为局部自由度数，导热工作量为 O(B*Q*n²*d)，
     * 容量和对流为 O(B*Q*n²)，体源和通量为 O(B*Q*n)。
     * CUDA 操作失败直接抛出异常。返回非零状态时对应输出可能已部分写入。
     *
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
     *
     * 第 e 个实体的两输入在 [e*dofs,(e+1)*dofs) 内逐项对齐。加法写入输出后同步回读 count
     * 个状态。零表示该实体成功，非零时关联的局部向量可能只被部分写入。计算和设备读写量均随 count*dofs 线性增长。
     *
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
     * @brief 按源定义关联的顺序生成并累加体载荷批次。
     *
     * @details
     * 建立 count*points 个零系数并调用 integrate
     * 得到零载荷批。在活动行关联表中查找最大来源数，逐来源槽遍历。每轮清零系数数组，对具有当前槽的单元读取对应源值并广播至所有积分点，随后积分本项并使用
     * add 更新累加结果。
     *
     * 这种顺序保留逐源积分和逐项相加各自的数值检查，关联不足的单元在该轮贡献为零。若最大来源数为 S，则执行 S+1
     * 次积分、S 次加法，外层主机系数空间为 O(count*points)。回调按值传入，可借用上层批次计划；异常直接传播。
     *
     * @par 关联数据与回调
     * offsets 和 indices 表示活动单元到源定义的压缩关联。
     * rowAt 将当前积分批内位置转换为全局活动行，因此允许批次包含不连续的活动行。
     * sourceValue 按源定义下标返回给定时刻的体源密度。
     * integrate 接收按批次实体和积分点排列的样本，add 将同一局部顺序下的两批载荷相加。
     * 它们可捕获实际设备计划、状态检查及工作区。
     *
     * @par 累积过程
     * 1. 分配 count*points 个零样本并积分，建立与本批几何一致的初始载荷。
     * 2. 扫描批次所对应活动行的关联段，寻找最大来源数 S。
     * 3. 对 slot=0 到 S-1，清零整个样本数组。每个单元若存在这个来源槽，
     *    取其实际源密度并填充本单元对应的所有积分点，缺少该槽时保持零。
     * 4. 调用 integrate 生成该槽局部载荷，再使用 add 将其累加到 sum。
     * 5. 返回 sum。若整批无任何关联，直接返回第一步的零载荷。
     * 例如两个单元分别关联三个源和一个源，首轮都贡献，后两轮只有第一个单元有源值。
     * 逐项积分及相加顺序使每个来源的校验点与单项组装路径一致。
     * 即使不同来源的值最终抵消，仍会经过各自的积分及累加检查。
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
