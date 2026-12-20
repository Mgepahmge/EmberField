/**
 * @file src/Frontend/IO/Result/VtuEmitter.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 将 VTU 标量编码到借用输出流。
 *
 * @details
 * 编码器按文本或二进制模式写入数值，二进制路径通过有界缓冲保留要求的字节序。调用方在写完一段后刷新并检查输出流。
 */
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <ostream>
#include "Encoding.cuh"

namespace emberfield::io::detail {
    /**
     * @brief 分块编码小端二进制，避免逐标量系统写入。
     * @code
     * Emitter out(stream,true);
     * @endcode
     */
    class Emitter {
    public:
        /*!
         * @brief 借用流。
         * @param[in] stream 流。
         * @param[in] binary 二进制开关。
         * @pre 流有效。
         * @note 无返回值。
         * @code
         * Emitter out(s,true);
         * @endcode
         */
        Emitter(std::ostream& stream, bool binary) : stream_(stream), binary_(binary) {}

        /*!
         * @brief 编码一个数。
         * @tparam T 算术类型。
         * @param[in] value 值。
         * @pre 有限/范围已校验。
         * @note 无返回值。
         * @code
         * out.scalar(3.);
         * @endcode
         */
        template <class T>
            requires(std::integral<T> || std::floating_point<T>)
        void scalar(T value) {
            if (!binary_) {
                stream_ << +value << ' ';
                return;
            }
            auto bytes = std::bit_cast<std::array<char, sizeof(T)>>(value);
            if constexpr (std::endian::native == std::endian::big) {
                std::reverse(bytes.begin(), bytes.end());
            }
            if (used_ + bytes.size() > buffer_.size()) {
                flush();
            }
            std::copy(bytes.begin(), bytes.end(), buffer_.begin() + static_cast<std::ptrdiff_t>(used_));
            used_ += bytes.size();
        }

        /**
         * @brief 写出尾缓冲，无参数无前提。
         * @note 无返回值，IO错误抛异常。
         * @code
         * out.flush();
         * @endcode
         */
        void flush() {
            if (used_) {
                stream_.write(buffer_.data(), static_cast<std::streamsize>(used_));
                used_ = 0;
            }
            detail::checked(stream_);
        }

    private:
        std::ostream& stream_; //!< 借用流。
        bool binary_; //!< 编码方式。
        std::array<char, 65536> buffer_{}; //!< 有界缓冲。
        std::size_t used_{}; //!< 已用字节。
    };
} // namespace emberfield::io::detail
