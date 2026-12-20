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
     * 检查材料标识符和引用、正导热系数以及热容量的两种互斥表示。瞬态须提供体热容，或同时提供密度与比热。体域选择器须与分析同维，边界低一维。标量场按用途检查取值范围，允许时变的场还检查分段预算及已折叠数值。实际物理组、材料覆盖和外侧身份由
     * bindCase 核对。
     *
     * @par 分析时间与输出
     * 瞬态要求初态和时间区间，检查起止、步长、上限及浮点时间是否可推进。求解配置检查容差、迭代上限、初猜和方法与预条件子的组合。输出部分核对必需温度场、重复项、热平衡容差以及监测与预算。
     *
     * @par 标量场和诊断定位
     *
     * 密度使用有限且严格为正的常量。导热系数、比热和体积热容可提供已准备的温度函数。
     * 检查每个已经折叠为常量的显式分段。只有显式区间无法覆盖全域时，才对已折叠的
     * 默认公式执行正值检查。密度和比热都能取到全域常量时，另外检查乘积是否有限且为正。
     * 定义校验同时检查材料温度区间的端点和非线性求解配置。候选积分点的温度范围及物性正值由变物性求解路径检查。
     *
     * 初温是有限非负常量。体源和外向热流允许带符号的有限值，规定温度、传热系数和环境温度
     * 要求非负。源项与边界参数使用时间表达式，稳态要求全域常量。已折叠数值按字段检查；
     * 依赖时刻的结果在实际取样时检查。各分段公式均有可定位的字段路径。
     *
     * maxStringBytes_ 按字符串的字节数计量。maxSelectorDepth_ 从每棵树的根节点计为
     * 1。工况函数分段、材料函数分段和选择器节点与预检的顶层记录共用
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
     * @brief 判断一种材料在指定分析中是否需要走变物性路径。
     *
     * @details 先查询导热系数是否存在全域常量。直接设置的常量以及无分段且已折叠的默认公式
     * 均可用于常物性求解。存在显式分段、默认公式仍需解释执行或设置了有效温度区间时，该材料需要变物性路径。
     *
     * 若导热系数具有无显式温区的全域常量，稳态可直接选择常物性路径。瞬态继续检查体积热容，采用密度与比热形式时检查
     * 比热，密度已由定义校验保证为常量。本函数只读取参数表示，不求值或验证物理范围。
     * 调用方应根据网格绑定结果选出实际参与分析的材料，再汇总各材料的判定。
     *
     * @param[in] material 已通过定义校验的材料。
     * @param[in] analysis 稳态或瞬态分析类型。
     * @pre 材料已经通过与本次分析类型对应的定义校验。
     * @retval true 分析使用的材料参数包含分段、仍需解释执行的公式或显式温度区间。
     * @retval false 该分析只使用常物性。
     *
     * @see emberfield::problem::materialConstant
     * @see emberfield::problem::prepareThermalCase
     */
    [[nodiscard]] bool usesTemperatureDependentMaterial(const Material& material, AnalysisType analysis) noexcept;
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
