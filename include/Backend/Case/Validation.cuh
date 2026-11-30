/**
 * @file include/Backend/Case/Validation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 验证内存物理定义的语义、单位范围及预算。
 *
 * @details
 * 验证器检查分析方式、时间区间、材料、区域表达式与各类条件的逻辑约束。在绑定前取得诊断可以区分物理定义错误与随后才可确定的网格引用错误。
 *
 * 诊断按调用方配置的容量收集。验证入口接收类型化结构，JSON 解析与文件路径处理由 Frontend 执行。
 */
#pragma once
#include <Core/DataStructure/Case/Definition.cuh>

/**
 * @brief 提供不读取网格、不创建GPU资源的定义校验。
 */
namespace emberfield::problem {
    /*!
     * @brief 校验完整定义，不修改输入。
     *
     * @details
     * 先验证限额并预检顶层记录数量，再检查协议版本、分析维数、材料和热边界、时间覆盖、线性求解及输出定义。诊断带有字段路径，便于将问题反馈到算例输入。
     *
     * 该入口仅借用内存定义。静态检查通过后可进入
     * bindCase，由绑定处理依赖实际网格成员和拓扑的检查。遇到记录或诊断预算限制时，以报告中的信息为准。
     *
     * @throws std::invalid_argument 资源限额包含零值。
     *
     * @param[in] definition 程序化或文件构造的定义。
     * @param[in] limits 递归、记录、文本和诊断限额。
     * @pre 所有限额为正；无物理合法性前提。
     * @return 可聚合诊断；无错误仅表示静态定义合法，不表示网格绑定或可计算。
     * @throws std::invalid_argument 限额为零。标准分配异常向上传递。
     * @code{.cpp}
     * auto report = validateCase(definition);
     * if (report.hasErrors()) {
     *     return;
     * }
     * @endcode
     */
    [[nodiscard]] Diagnostics validateCase(const CaseDefinition& definition, CaseLimits limits = {});
    /*!
     * @brief 校验资源限额。
     *
     * @details
     * 校验读取、静态检查和选择器解析过程中共用的资源上限。字节、记录、字符串、嵌套深度、选择器深度和诊断条数均须为正。
     *
     * 独立入口适用于在开始读取或分配之前检查调用方的限制配置，失败时立即报告参数错误。
     *
     * @throws std::invalid_argument 任一资源上限为零。
     *
     * @param[in] limits 待检查限额。
     * @pre 无。
     * @note 无返回值；任一零限额抛invalid_argument。
     * @code{.cpp}
     * validateLimits(limits);
     * @endcode
     */
    void validateLimits(const CaseLimits& limits);
} // namespace emberfield::problem
