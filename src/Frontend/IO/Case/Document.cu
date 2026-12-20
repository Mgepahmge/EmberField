/**
 * @file src/Frontend/IO/Case/Document.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 文件来源、发布选项及内存物理定义的联合校验。
 *
 * @details 在文件协议和内存数据表示之间转换。
 */
#include <Backend/Case/Validation.cuh>
#include <Frontend/IO/Case/Document.cuh>

namespace emberfield::io {
    problem::Diagnostics validateDocument(const CaseDocument& c, problem::CaseLimits limits) {
        auto diagnostics = problem::validateCase(c, limits);
        const auto error = [&](std::string code, std::string path, std::string message) {
            problem::Diagnostic diagnostic;
            diagnostic.code_ = std::move(code);
            diagnostic.path_ = std::move(path);
            diagnostic.message_ = std::move(message);
            diagnostics.add(std::move(diagnostic));
        };
        const auto text = [&](const std::string& value, const std::string& path, bool required = false) {
            if ((required && value.empty()) || value.size() > limits.maxStringBytes_) {
                error("INVALID_STRING", path, "字符串为空或超过长度限额");
            }
        };
        const bool transient = c.analysis_.type_ == problem::AnalysisType::Transient;
        text(c.mesh_.path_.generic_string(), "/mesh/path");
        text(c.publication_.directory_.generic_string(), "/output/directory", true);
        if (c.mesh_.path_.generic_string().find('\0') != std::string::npos ||
            c.publication_.directory_.generic_string().find('\0') != std::string::npos) {
            error("INVALID_VALUE", "/", "文件路径不得含嵌入NUL字符");
        }
        if (c.mesh_.format_ != "msh") {
            error("UNSUPPORTED_CAPABILITY", "/mesh/format", "网格格式必须为msh");
        }
        if (!transient &&
            (c.publication_.everySteps_ || c.publication_.includeInitial_ || !c.publication_.includeFinal_)) {
            error("INVALID_MODE", "/output", "稳态禁止时间频率和初始输出，且必须输出最终状态");
        }
        if (c.publication_.everySteps_ && !*c.publication_.everySteps_) {
            error("INVALID_VALUE", "/output/schedule/interval", "输出步数间隔必须为正");
        }
        if (c.publication_.encoding_ != OutputEncoding::Ascii &&
            c.publication_.encoding_ != OutputEncoding::AppendedRaw) {
            error("INVALID_VALUE", "/output/encoding", "未知编码");
        }
        return diagnostics;
    }
} // namespace emberfield::io
