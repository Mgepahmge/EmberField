/**
 * @file src/Backend/version.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现 EmberField 库版本查询接口。
 *
 * @details 实现公共版本查询，返回当前构建所定义的项目版本字符串。
 */

#include <Backend/version.cuh>

namespace emberfield {

    Version version() noexcept { return {0, 1, 0}; }

} // namespace emberfield
