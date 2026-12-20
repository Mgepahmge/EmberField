/**
 * @file include/Frontend/IO/Case/Case.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 将严格 UTF-8 JSON 读取为带来源位置的热算例文档。
 *
 * @details
 * 流接口由调用方指定相对路径基准，文件接口使用算例文件的父目录。两者共享受限解析、字段转换和联合校验，成功时返回可供
 * Frontend 加载网格、配置结果发布及调用 Backend 的类型化数据。
 */
#pragma once
#include <Backend/Case/Validation.cuh>
#include <Frontend/IO/Case/Document.cuh>
#include <Frontend/ResourceLimits.cuh>
#include <iosfwd>
#include <map>

namespace emberfield::io {
    /**
     * @struct emberfield::io::SourceLocation
     * @brief 描述 JSON 输入中一个已记录位置。
     *
     * @details
     * source_ 保存调用方提供的来源标识。行和列均从 1 开始，列号按当前行中的 UTF-8 字节递增。
     */
    struct SourceLocation {
        std::string source_; //!< 文件名或调用者提供的来源标识。
        std::size_t line_{1}; //!< 一基行号。
        std::size_t column_{1}; //!< 一基列号。
    };

    /**
     * @struct emberfield::io::CaseReadResult
     * @brief 保存算例文档、诊断和 JSON Pointer 来源映射。
     *
     * @details
     * definition_ 有值时可用其中的网格路径进入加载和绑定流程。诊断中可含警告，错误会阻止文档发布。locations_
     * 在解析过程中逐步填写，失败时可保留已经记录的位置。类型化校验的字段路径若没有精确匹配位置，会向父路径查找。
     *
     * 诊断条数受限，达到容量后仍可通过 hasErrors() 取得总体错误状态。调用方可以按 diagnostic.path_
     * 定位字段，按附带来源、行和列显示对应文本位置。
     */
    struct CaseReadResult {
        std::optional<CaseDocument> definition_; //!< 完整合法定义。
        problem::Diagnostics diagnostics_; //!< 输入诊断。
        std::map<std::string, SourceLocation> locations_; //!< JSON Pointer到来源位置。
    };

    /*!
     * @brief 从输入流当前位置读取完整算例 JSON，应用输出覆盖并校验。
     *
     * @details
     * 先核对资源限额和绝对基目录，再按字节限额读到流末尾。词法预检检查 UTF-8 和数字拼写，拒绝超出有符号 64
     * 位范围的整数字面量，避免标识符经双精度回退失真。受限解析记录 JSON Pointer
     * 对应的位置，并检查重复键、字符串、值数量及嵌套深度。根值后只允许空白。
     *
     * @par 字段转换与路径
     * 把 JSON
     * 转成算例、网格来源和发布选项，拒绝未知字段及不适用的字段类型。随后逐字段应用外部输出预算覆盖。瞬态省略帧间隔时取
     * 1，省略初始帧开关时取 true。相对网格路径和输出目录以 baseDirectory
     * 为基准执行词法归一化。该步骤可处理尚未创建的路径，网格加载由后续调用完成。
     *
     * @par 材料函数解码
     * 导热系数、质量比热和体积热容读取为表达式对象。先检查形参及默认公式字段、
     * 区间二元组与公式数组的配对和无穷端点标记，再调用表达式编译入口校验区间关系、
     * 公式语法与容量并折叠常量。结果持有源文本及程序，可以独立于输入流使用。
     * 体热源和边界数值字段复用同一表达式格式，形参表示绝对物理时间。密度与初始温度沿用常量字段。
     *
     * 语法或可静态确定的物理定义有误时，诊断路径指向相应表达式字段或子字段，并关联 JSON 来源位置。
     * 稳态的热源和边界须可折叠为全域常量。瞬态公式的取值由执行时的实际工况时刻确定。
     * 材料对象可声明 validTemperatureRange。读入后保留闭合有效温区，供候选物性求值检查。输入中的 nonlinearSolver
     * 单独保存 Picard 容差、迭代上限、松弛系数和可选稳态初猜。Backend
     * 热准备按活动材料和分析类型选择求解入口，调用方应继续检查该阶段的结果。
     *
     * @par 诊断和结果
     * 联合校验检查物理定义及文档设置。输入错误通过诊断返回，词法、语法和字段错误可附带位置。仅通过校验时填充文档，调用方应先检查
     * definition_ 再读取路径或传递定义。
     *
     * @param[in,out] input 借用的输入流，从当前位置消费输入。
     * @param[in] baseDirectory 解释文档相对路径的绝对基目录。
     * @param[in] source 用于定位诊断的来源标识，可为空。
     * @param[in] limits 输入字节、解析、选择树和语义校验的资源预算。
     * @param[in] outputLimits 校验前应用的输出限额覆盖，缺省项保留文档配置。
     * @return 文档及诊断，解析或校验失败时 definition_ 为空。
     * @throws std::invalid_argument 基目录并非绝对路径或任一限额为零。
     * @throws std::ios_base::failure 启用流异常时，底层读取异常可传播。
     */
    [[nodiscard]] CaseReadResult readCase(std::istream& input, const std::filesystem::path& baseDirectory,
                                          std::string source = {}, problem::CaseLimits limits = {},
                                          const problem::OutputLimitOverrides& outputLimits = {});
    /*!
     * @brief 从文件读取算例，以文件父目录解释文档内的相对引用。
     *
     * @details
     * 首先把调用方给出的路径转为绝对路径。相对的 path
     * 从进程工作目录查找。二进制打开后，将文件名作为来源标识、父目录作为基准交给
     * readCase()。这样同一配置中的网格路径和输出目录始终相对于配置文件解释。
     *
     * 无法确定绝对路径或打开文件时，返回带 IO_ERROR 的结果。文件内容有问题时使用流接口的诊断。成功文档可交给网格加载和
     * Backend 准备流程。
     * 合法的材料函数随文档一并返回，求解路径由 Backend 准备阶段确定。
     *
     * @param[in] path 算例 JSON 文件的本机路径。
     * @param[in] limits 文档读取与校验预算。
     * @param[in] outputLimits 校验前逐字段应用的输出预算覆盖。
     * @return 算例文档、定位信息与诊断。
     * @throws std::invalid_argument 任一资源限额为零。
     * @see readCase
     */
    [[nodiscard]] CaseReadResult loadCase(const std::filesystem::path& path, problem::CaseLimits limits = {},
                                          const problem::OutputLimitOverrides& outputLimits = {});
} // namespace emberfield::io
