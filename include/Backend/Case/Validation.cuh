/**
 * @file include/Backend/Case/Validation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 校验内存热算例的语义与规模。
 *
 * @details
 * 校验覆盖分析模式、材料与条件、选择表达式、时间设置、线性求解和输出请求。报告使用字段路径定位定义问题，供调用方修正输入后重试。
 */
#pragma once
#include <Core/DataStructure/Case/Definition.cuh>

/**
 * @brief 提供不读取网格、不创建GPU资源的定义校验。
 */
namespace emberfield::problem {
    /*!
     * @brief 汇总绑定前能够确定的算例定义错误。
     *
     * @details
     * 先验证资源限额，再累计材料、分配、源、边界、初温覆盖、监测与输出场记录。顶层记录预算耗尽时提前返回。随后按字段检查协议版本、正坐标比例、二维正厚度及三维厚度缺省要求。
     *
     * @par 材料、条件与选择范围
     * 检查材料标识符和引用、正导热系数以及热容量的两种互斥表示。瞬态须提供体热容，或同时提供密度与比热。体域选择器须与分析同维，边界低一维。标量场按用途检查取值范围，允许时变的场还检查时间表节点和区间覆盖。实际物理组、材料覆盖和外侧身份由
     * bindCase 核对。
     *
     * @par 分析时间与输出
     * 瞬态要求初态和时间区间，检查起止、步长、上限及浮点时间是否可推进。求解配置检查容差、迭代上限、初猜和方法与预条件子的组合。输出部分核对必需温度场、重复项、热平衡容差以及监测与预算。
     *
     * @par 标量场和诊断定位
     *
     * 导热系数、密度、比热和体热容是严格正的常量。初温是非负的常量。体源和外向热流允许带符号的有限值，规定温度、传热系数和环境温度要求非负。仅瞬态的源项与边界参数允许时间表。时间表采用
     * Error 策略时须覆盖起点到终点的闭区间，采用 Hold 时可沿用最近端点的值。时间表每个节点的值都有独立的诊断路径。
     *
     * maxStringBytes_ 按字符串的字节数计量。maxSelectorDepth_ 从每棵树的根节点计为
     * 1。时间表节点和选择器节点与预检的顶层记录共用
     * maxValues_。字段校验可以累计多条错误，超长分支会提前停止遍历。调用方以 hasErrors() 判断能否继续，entries()
     * 提供可保存的具体路径和原因。
     *
     * @param[in] definition 待核对的内存定义。
     * @param[in] limits 记录、文本、选择树和诊断容量等限制。
     * @return 本次诊断。诊断截断后仍保留错误状态。
     * @throws std::invalid_argument 任一配置上限为零。
     */
    [[nodiscard]] Diagnostics validateCase(const CaseDefinition& definition, CaseLimits limits = {});
    /*!
     * @brief 检查字节、值记录、字符串字节、嵌套深度、选择树深度和诊断数六项限额。
     *
     * @details
     * 可在读取、校验或解析前单独使用。各后续入口按自身工作范围消费对应预算。
     *
     * maxBytes_ 与 maxNesting_ 为读取阶段提供总字节数和通用嵌套深度配额。内存语义检查使用
     * maxValues_、maxStringBytes_、maxSelectorDepth_ 及 maxDiagnostics_，各阶段分别计量。
     *
     * @param[in] limits 待检查的限额。
     * @throws std::invalid_argument 任一项为零。
     */
    void validateLimits(const CaseLimits& limits);
} // namespace emberfield::problem
