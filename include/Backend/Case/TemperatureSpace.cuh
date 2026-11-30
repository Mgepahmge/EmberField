/**
 * @file include/Backend/Case/TemperatureSpace.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 为已绑定热算例构造活动域的温度离散空间。
 *
 * @details 根据绑定模型的活动单元选择支持的一阶连续 Lagrange 单纯形，并将与输入行序一致的有限元键交给空间工厂。
 *
 * 准备结果记录空间阶段的诊断和可用对象，后续几何、条件和组装共享同一个空间，而网格文件读取属于 Frontend。
 */
#pragma once
#include <Backend/Case/Binding.cuh>
#include <Backend/FEM/Space/Space.cuh>

namespace emberfield::problem {
    /**
     * @struct emberfield::problem::TemperatureSpaceResult
     * @brief 温度空间准备结果；成功仅证明编号完成，不代表算例可执行。
     * @code{.cpp}
     * if (result.space_) {
     *     inspect(result.space_->dofCount());
     * }
     * @endcode
     */
    struct TemperatureSpaceResult {
        std::shared_ptr<const fem::FiniteElementSpace> space_; //!< 未施加约束的只读温度空间。
        Diagnostics diagnostics_; //!< 算例诊断，保留底层截断错误状态。
    };
    /*!
     * @brief 根据热算例活动域生成温度自由度空间。
     *
     * @details
     * 按绑定中的活动行识别三角形或四面体的连续一阶 Lagrange 键，并把元素键与原活动单元顺序一同交给有限元空间工厂。
     * 相同网格节点在相邻单元处共用温度自由度。
     *
     * 返回的空间必须与绑定共享同一份网格，后续准备用此身份防止误将其他网格或其他活动域的对象混用。若单元布局不受支持或超过预算，通过结果保留诊断。
     * @param[in] bound 已通过身份绑定的算例。
     * @param[in] limits 空间资源上限，各项为正。
     * @pre 底层Mesh不得通过其他别名替换、移动或修改；调用者保证几何共形。
     * @return 空间与诊断；周期物理策略尚未定义时拒绝，不修改BoundCase。
     * @throws std::invalid_argument 非法限额；标准资源异常传播。
     *
     * @code{.cpp}
     * auto space = buildTemperatureSpace(bound);
     * @endcode
     */
    [[nodiscard]] TemperatureSpaceResult buildTemperatureSpace(const BoundCase& bound, fem::SpaceLimits limits = {});
} // namespace emberfield::problem
