/**
 * @file src/Frontend/IO/Mesh/NumericStreams.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供 MSH 数值流读写的内部实现。
 *
 * @details 读取器管理受限文本数值及二进制字节序，写入器按格式保存标量与标签。数值读取与网格结构解释由配套入口组合。
 */
#pragma once
#include <Frontend/IO/Mesh/Msh.cuh>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace emberfield::io::msh_detail {
    using namespace mesh;

    /*!
     * @brief 报告带格式上下文的错误。
     * @param[in] message 具体原因。
     * @pre 无。
     * @note 不返回，抛runtime_error。
     * @code
     * fail("invalid header");
     * @endcode
     */
    [[noreturn]] inline void fail(const std::string& message) { throw std::runtime_error("MSH: " + message); }

    /**
     * @brief 有界读取器；仅在格式声明的数值区读取二进制。
     * @code
     * Reader reader(bytes,limits);
     * @endcode
     */
    class Reader {
    public:
        std::istringstream stream_; //!< 已受总字节限额约束的源数据。
        MshLimits limits_; //!< 记录和字节上限。
        bool binary_{}; //!< 当前文件数值编码。
        bool swap_{}; //!< 源字节序是否与本机相反。
        int width_{8}; //!< size_t编码宽度，支持4或8。
        std::string version_; //!< 仅支持2.2或4.1。

        /*!
         * @brief 创建读取器。
         * @param[in] bytes 输入副本。
         * @param[in] limits 限额。
         * @pre 已检查大小。
         * @note 无返回值。
         * @code
         * Reader r(bytes,limits);
         * @endcode
         */
        Reader(const std::string& bytes, MshLimits limits) :
            stream_(bytes, std::ios::in | std::ios::binary), limits_(limits) {}

        /**
         * @brief 读取并去除CR的完整文本行，无参数。
         * @pre 流有效。
         * @return 文本；截断抛异常。
         * @code
         * auto line=r.line();
         * @endcode
         */
        std::string line() {
            std::string s;
            if (!std::getline(stream_, s)) {
                fail("truncated text record");
            }
            if (!s.empty() && s.back() == '\r') {
                s.pop_back();
            }
            return s;
        }

        /**
         * @brief 跳过段间空白并读取标记。
         * @pre 段外调用。
         * @return 段标记或EOF空串。
         * @code
         * auto marker=r.marker();
         * @endcode
         */
        std::string marker() {
            std::string s;
            while (std::getline(stream_, s)) {
                if (!s.empty() && s.back() == '\r') {
                    s.pop_back();
                }
                if (s.find_first_not_of(" \t") != std::string::npos) {
                    return s;
                }
            }
            return {};
        }

        /**
         * @brief 消费数值区后的唯一换行。
         * @pre 数值区刚结束。
         * @note 无返回值。
         * @code
         * r.newline();
         * @endcode
         */
        void newline() {
            if (!binary_) {
                auto s = line();
                if (s.find_first_not_of(" \t") != std::string::npos) {
                    fail("extra numeric fields");
                }
            }
            else {
                char c{};
                if (!stream_.get(c)) {
                    fail("missing binary newline");
                }
                if (c == '\r' && !stream_.get(c)) {
                    fail("missing LF");
                }
                if (c != '\n') {
                    fail("invalid binary boundary");
                }
            }
        }

        /**
         * @brief 读取可选换字节序的原始数值。
         * @tparam T 平凡算术类型。
         * @pre 容量足够。
         * @return 读取值。
         * @code
         * auto i=r.raw<int>();
         * @endcode
         */
        template <class T>
            requires std::is_arithmetic_v<T>
        T raw() {
            std::array<char, sizeof(T)> bytes{};
            if (!stream_.read(bytes.data(), bytes.size())) {
                fail("truncated binary payload");
            }
            if (swap_) {
                std::reverse(bytes.begin(), bytes.end());
            }
            T value;
            std::memcpy(&value, bytes.data(), sizeof(T));
            return value;
        }

        /**
         * @brief 读取文本token或二进制数值。
         * @tparam T 算术类型。
         * @pre 编码正确。
         * @return 数值；非法和非有限浮点被拒绝。
         * @code
         * auto n=r.number<int>();
         * @endcode
         */
        template <class T>
            requires std::is_arithmetic_v<T>
        T number() {
            T value{};
            if (binary_) {
                value = raw<T>();
            }
            else {
                std::string token;
                if (!(stream_ >> token)) {
                    fail("truncated numeric token");
                }
                if constexpr (std::is_integral_v<T>) {
                    auto result = std::from_chars(token.data(), token.data() + token.size(), value);
                    if (result.ec != std::errc{} || result.ptr != token.data() + token.size()) {
                        fail("invalid integer");
                    }
                }
                else {
                    std::istringstream parse(token);
                    parse.imbue(std::locale::classic());
                    char extra;
                    if (!(parse >> value) || parse >> extra) {
                        fail("invalid floating point");
                    }
                }
            }
            if constexpr (std::is_floating_point_v<T>) {
                if (!std::isfinite(value)) {
                    fail("nonfinite value");
                }
            }
            return value;
        }

        /**
         * @brief 读取文件size_t宽度的无符号数。
         * @pre header已读。
         * @return 64位值。
         * @code
         * auto tag=r.size();
         * @endcode
         */
        Tag size() {
            if (!binary_) {
                return number<Tag>();
            }
            return width_ == 8 ? raw<std::uint64_t>() : raw<std::uint32_t>();
        }

        /*!
         * @brief 限制一个记录数量。
         * @param[in] n 待检查数量。
         * @pre 无。
         * @return 宿主size_t。
         * @code
         * auto count=r.count(r.size());
         * @endcode
         */
        Index count(Tag n) {
            if (n > limits_.maxRecords_ || n > std::numeric_limits<Index>::max()) {
                fail("record limit exceeded");
            }
            return static_cast<Index>(n);
        }

        /**
         * @brief 读取size_t列表长度。
         * @pre header已读。
         * @return 有界长度。
         * @code
         * auto n=r.count();
         * @endcode
         */
        Index count() { return count(size()); }

        /*!
         * @brief 检查段末标记。
         * @param[in] name 段名。
         * @pre 仍位于数值段末。
         * @note 无返回值。
         * @code
         * r.end("Nodes");
         * @endcode
         */
        void end(const char* name) {
            newline();
            if (marker() != std::string("$End") + name) {
                fail(std::string("missing end of ") + name);
            }
        }
    };

    /*!
     * @brief 追加一维可变长读取值。
     *
     * @tparam T 算术类型。
     *
     * @param[in] r 读取器。
     * @param[in] n 数量。
     *
     * @pre n受限额约束。
     *
     * @return 读取数组。
     *
     * @code
     * auto v=values<int>(r,n);
     * @endcode
     */
    template <class T>
        requires std::is_arithmetic_v<T>
    std::vector<T> values(Reader& r, Index n) {
        std::vector<T> out;
        out.reserve(r.count(n));
        for (Index i = 0; i < n; ++i) {
            out.push_back(r.number<T>());
        }
        return out;
    }

    /**
     * @brief 数值编码器，文本仅用max_digits10，二进制使用明确64位size_t。
     * @code
     * Writer writer(output,encoding);
     * @endcode
     */
    class Writer {
    public:
        std::ostream& stream_; //!< 借用目标流。
        bool binary_; //!< 数值编码。

        /*!
         * @brief 创建写出器。
         * @param[in] stream 流。
         * @param[in] encoding 编码。
         * @pre 流有效。
         * @note 无返回值。
         * @code
         * Writer w(out,MshEncoding::Ascii);
         * @endcode
         */
        Writer(std::ostream& stream, MshEncoding encoding) :
            stream_(stream), binary_(encoding == MshEncoding::Binary) {}

        /*!
         * @brief 写一个算术值。
         * @tparam T 算术类型。
         * @param[in] value 数值。
         * @pre 类型与格式一致。
         * @note 无返回值。
         * @code
         * w.number(3);
         * @endcode
         */
        template <class T>
            requires std::is_arithmetic_v<T>
        void number(T value) {
            if (binary_) {
                stream_.write(reinterpret_cast<const char*>(&value), sizeof(T));
            }
            else {
                stream_ << value << ' ';
            }
        }

        /*!
         * @brief 写64位无符号字段。
         * @param[in] value 数量或标签。
         * @pre 可表示。
         * @note 无返回值。
         * @code
         * w.size(3);
         * @endcode
         */
        void size(Tag value) { number<std::uint64_t>(value); }

        /**
         * @brief 结束ASCII记录；二进制不插入字节。无参数、无前提、无返回值。
         * @code
         * w.line();
         * @endcode
         */
        void line() {
            if (!binary_) {
                stream_ << '\n';
            }
        }

        /*!
         * @brief 写段开始。
         * @param[in] name 段名。
         * @pre 段外。
         * @note 无返回值。
         * @code
         * w.begin("Nodes");
         * @endcode
         */
        void begin(const char* name) { stream_ << '$' << name << '\n'; }

        /*!
         * @brief 写段结束。
         * @param[in] name 段名。
         * @pre 已完成数值payload。
         * @note 无返回值。
         * @code
         * w.end("Nodes");
         * @endcode
         */
        void end(const char* name) { stream_ << '\n' << "$End" << name << '\n'; }
    };
} // namespace emberfield::io::msh_detail
