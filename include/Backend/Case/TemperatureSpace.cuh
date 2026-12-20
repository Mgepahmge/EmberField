/**
 * @file include/Backend/Case/TemperatureSpace.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 从绑定活动域构建连续标量温度空间。
 *
 * @details
 * 适配保留网格身份和活动行顺序，把离散阶次和元型交给通用 FEM 空间构建器。条件准备、局部积分和组装随后共用同一编号。
 */
#pragma once
#include <Backend/Case/Binding.cuh>
#include <Backend/FEM/Space/Space.cuh>

namespace emberfield::problem {
    /**
     * @struct emberfield::problem::TemperatureSpaceResult
     * @brief 保存全温度空间和构建诊断。
     *
     * @details
     * 空间为空时通过诊断定位原因。成功空间保留规定温度所在的自由度，条件准备随后生成约束表。
     *
     * 诊断的单元标签来自绑定网格，可用它定位原始网格中的单元。成功后保留该指针，并与生成它的 BoundCase
     * 一起传给准备入口，使材料、源和温度空间保持同一活动行布局。
     */
    struct TemperatureSpaceResult {
        std::shared_ptr<const fem::FiniteElementSpace> space_; //!< 未施加约束的只读温度空间。
        Diagnostics diagnostics_; //!< 算例诊断，保留底层截断错误状态。
    };

    /*!
     * @brief 按绑定活动行生成连续 Lagrange 元型并构建温度自由度编号。
     *
     * @details
     * 先检查四项空间限额。含任意周期关系的网格返回
     * SPACE_PERIODIC_POLICY_REQUIRED。随后检查活动单元数和单元类型维数是否符合分析模式。
     *
     * 每个元型键由单元块的族、连续 Lagrange
     * 基函数和算例阶次组成。通用构建器共享原网格并读取活动序列及相应元型，建立局部到全局映射。成功空间仍须通过后续热准备的元型适用性检查。
     *
     * 底层问题转换到 /discretization，能定位单元时附原网格持久标签。底层报告截断时保留失败状态。
     *
     * @par 编号与下游契约
     *
     * 活动行是算例绑定产生的紧凑序列，网格可以含其他域和边界单元。只为活动行请求元型键。共享节点对应的连续温度自由度由通用
     * FEM 构建器处理。条件准备按局部到全局映射展开初温和规定温度，几何准备依据同一局部序取得积分与导数。
     *
     * maxCells_ 限制活动行数，maxLocalDofs_ 和 maxGlobalDofs_
     * 分别限制各活动行局部自由度的累计数与唯一全局自由度数。给定阶次由通用空间构建器检查目录，热准备还要求与分析维数相匹配的
     * Triangle3 或 Tet4 连续 P1 布局。
     *
     * @param[in] bound 提供网格、活动行及离散定义的绑定对象。
     * @param[in] limits 活动单元、局部与全局自由度、诊断条数四项限额。
     * @return 全温度空间和诊断。存在错误时 space_ 为空。
     * @throws std::invalid_argument 任一空间限额为零。
     * @see emberfield::fem::buildFiniteElementSpace
     */
    [[nodiscard]] TemperatureSpaceResult buildTemperatureSpace(const BoundCase& bound, fem::SpaceLimits limits = {});
} // namespace emberfield::problem
