/**
 * @file include/Core/DataStructure/Case/Diagnostics.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 保存结构化算例诊断和有限收集状态。
 *
 * @details
 * 诊断描述严重级别、对象路径、可选网格身份和源位置。收集器分别维护错误判定及可保存的记录数，预算截断后仍保留失败结论。
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

/**
 * @brief 提供物理算例定义、校验与网格绑定，不承担文件编码和组装。
 */
namespace emberfield::problem {
    /**
     * @enum Severity
     * @brief 区分阻断当前阶段的错误与不改变输入的警告。
     */
    enum class Severity {
        Error, //!< 导致当前阶段失败的诊断。
        Warning //!< 提醒调用方关注的诊断。
    };

    /**
     * @struct emberfield::problem::Diagnostic
     * @brief 保存单条可读且可机器识别的算例诊断。
     *
     * @details code_ 用于稳定识别诊断，path_ 指向逻辑字段。存在确定的网格对象或输入文件位置时，
     * 可同时保留其标签及源位置。程序化输入可只提供语义路径。
     */
    struct Diagnostic {
        Severity severity_{Severity::Error}; //!< 严重级别。
        std::string code_{}; //!< 稳定机器可读错误码。
        std::string path_{}; //!< 逻辑字段路径，采用JSON Pointer形式。
        std::string objectId_{}; //!< 相关定义的id。
        std::optional<std::uint64_t> meshTag_{}; //!< 相关持久网格标签。
        std::string message_{}; //!< 中文解释。
        std::string suggestion_{}; //!< 可执行的修正建议。
        std::string source_{}; //!< 来源文件；程序化输入允许为空。
        std::optional<std::size_t> line_{}; //!< 一基行号，仅有依据时填写。
        std::optional<std::size_t> column_{}; //!< 一基列号。
    };

    /**
     * @struct emberfield::problem::CaseLimits
     * @brief 配置读取与语义校验使用的输入预算。
     *
     * @details 文件读取使用字节、值数、字符串和嵌套上限。程序化输入也受记录规模、
     * 字符串长度与选择器深度约束。maxDiagnostics_ 控制可保留的诊断数量，
     * 超限后的错误结论仍由 Diagnostics 跟踪。
     */
    struct CaseLimits {
        std::size_t maxBytes_{16 * 1024 * 1024}; //!< 最大配置字节数。
        std::size_t maxValues_{1000000}; //!< 最大JSON值或程序化定义记录数。
        std::size_t maxStringBytes_{1024 * 1024}; //!< 单字符串字节上限。
        std::size_t maxNesting_{128}; //!< JSON嵌套上限。
        std::size_t maxSelectorDepth_{64}; //!< 选择器递归上限。
        std::size_t maxDiagnostics_{100}; //!< 保存诊断条数上限，至少为1。
    };

    /**
     * @class emberfield::problem::Diagnostics
     * @brief 按限额收集诊断并独立记录错误结论。
     *
     * @details 保留最早加入的至多 limit 条诊断，维持插入顺序。
     * 后续诊断更新 omitted_，若为错误仍设置 hasErrors_。
     * 因此报告展示可遍历 entries()，流程是否失败应直接查看 hasErrors()。
     *
     * @par 合并和生命周期
     * append 按来源保存顺序追加诊断，来源的省略数量一并累加，已记录的错误状态也会传递。
     * 目标保留自己的限额。自合并使用调用前的值副本，效果与追加独立副本相同。
     * 借用 entries() 中的元素时，后续添加可能使引用和迭代器失效。
     * 添加或合并期间发生分配异常时，已更新的标志或已加入的记录可能保留。
     *
     * @code{.cpp}
     * Diagnostics report(1);
     * report.add({.severity_ = Severity::Warning, .code_ = "NOTICE"});
     * report.add({.severity_ = Severity::Error, .code_ = "INVALID_VALUE", .path_ = "/time"});
     * const bool blocked = report.hasErrors();
     * const auto omitted = report.omitted();
     * // blocked 为 true，omitted 为 1，entries() 仍只保存第一条警告。
     * @endcode
     */
    class Diagnostics {
    public:
        /*!
         * @brief 创建一个初始为空的限长诊断集合。
         * @param[in] limit 可保存的最大诊断条数，默认 100。
         * @throws std::invalid_argument 限额为零。
         */
        explicit Diagnostics(std::size_t limit = 100);
        /*!
         * @brief 记录诊断结论，容量允许时保存具体条目。
         *
         * @details 先根据严重级别更新错误标志，再判断是否有剩余容量。
         * 有容量时将条目移动到数组末尾，否则只增加省略计数。
         *
         * @param[in] value 按值交给收集器的诊断。
         * @throws std::bad_alloc 保存条目需要分配且分配失败。错误标志可能已更新。
         */
        void add(Diagnostic value);
        /*!
         * @brief 将另一集合的条目及截断状态合并到本集合。
         *
         * @details 先合并错误标志，再按顺序添加其保留条目，添加时服从目标限额。
         * 最终累加来源已经省略的条数。自合并先保存副本，再执行同一流程。
         *
         * @param[in] other 提供条目、错误标志与省略计数的来源。
         * @throws std::bad_alloc 复制或保存诊断时分配失败，非自合并路径可能留下部分追加结果。
         */
        void append(const Diagnostics& other);

        /*!
         * @brief 判断是否记录过错误。
         * @return 包含已保存及超出限额的错误。
         */
        [[nodiscard]] bool hasErrors() const noexcept { return hasErrors_; }

        /*!
         * @brief 借用当前保留的诊断数组。
         * @return 按添加顺序排列的数组引用，元素引用可能在随后添加时失效。
         */
        [[nodiscard]] const std::vector<Diagnostic>& entries() const noexcept { return entries_; }

        /*!
         * @brief 查询因限额而省略的诊断数。
         * @return 本集合直接省略和从来源合并的条数之和。
         */
        [[nodiscard]] std::size_t omitted() const noexcept { return omitted_; }

    private:
        std::size_t limit_; //!< 保存上限。
        bool hasErrors_{}; //!< 包含被截断的错误状态。
        std::size_t omitted_{}; //!< 省略计数。
        std::vector<Diagnostic> entries_; //!< 拥有诊断文本。
    };
} // namespace emberfield::problem
