/**
 * @file version.cu
 * @brief 演示通过公共头文件调用 EmberField 库版本查询接口。
 */

#include <Backend/version.cuh>

#include <iostream>

/**
 * @brief 查询并输出 EmberField 库版本，演示基础库的链接与调用。
 * @details 无参数。
 * @pre 无额外约束，不启动 CUDA 内核。
 * @return 正常结束时返回 0。
 * @code{.sh}
 * ./build/example/version
 * @endcode
 */
int main() {
    const auto currentVersion = emberfield::version();
    std::cout << "Example 1: EmberField library version " << currentVersion.major_ << '.' << currentVersion.minor_
              << '.' << currentVersion.patch_ << '\n';
    return 0;
}
