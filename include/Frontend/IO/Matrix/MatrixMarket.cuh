/**
 * @file include/Frontend/IO/Matrix/MatrixMarket.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 将 Matrix Market 坐标文本转换为主机 CSR。
 *
 * @details
 * 读取器核对格式、尺寸、记录数和坐标范围，依据对称声明展开非对角项。结果供求解前转换为所需的存储和索引格式。
 */
#pragma once
#include <istream>
#include <vector>

/**
 * @brief 提供文件格式解析，与 CUDA 存储及求解组件解耦。
 */
namespace emberfield::io {
    /**
     * @struct emberfield::io::HostCsr
     * @brief 按值持有双精度数值和 int 索引的主机 CSR。
     *
     * @details
     * offsets_ 长度为 rows_ + 1，以零开始，末项等于 indices_ 和 values_ 的长度。第 r 行占用从 offsets_[r] 到 offsets_[r
     * + 1] 的半开区间。空行对应相邻的相等偏移，零行矩阵的偏移仍包含首项零。
     *
     * 同一行的条目按坐标解析与镜像展开后的出现顺序保存，可以含重复列和显式零。需要规范 CSR
     * 的下游应按其输入契约整理列顺序及重复项。
     */
    struct HostCsr {
        int rows_{}; //!< 行数。
        int columns_{}; //!< 列数。
        std::vector<int> offsets_; //!< CSR 行偏移。
        std::vector<int> indices_; //!< 零基列索引。
        std::vector<double> values_; //!< 实数条目值。
    };

    /*!
     * @brief 读取 Matrix Market 的实数或整数坐标矩阵。
     *
     * @details
     * 首行须为 %%MatrixMarket matrix coordinate，后接 real 或 integer 和 general 或
     * symmetric。尺寸行声明行数、列数和原始坐标数，均可为零且须在 int
     * 范围内。首行之后跳过空行和以百分号开头的注释行。每条坐标按一基行列索引读取，数值存为 double。integer
     * 模式要求转换后的有限数值为整数。
     *
     * @par 对称展开与 CSR 布局
     * symmetric
     * 要求方阵，所有非对角项位于同一侧三角。每条非对角记录补入一条数值相同的转置记录，对角仅写入一次。展开后的条目数也须在
     * int
     * 范围内。读取完声明数量后拒绝额外数据行。随后按行计数及求前缀和，并按每行的输入次序填入列号和数值，重复坐标保留。
     *
     * @param[in,out] input 借用的文本流，从当前位置读取。
     * @return 独立持有的主机 CSR，列索引从零开始。
     * @throws std::runtime_error 格式不支持、条目数不符、尺寸或索引越界、数值无效、上下三角混用或流读取失败。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * #include <sstream>
     *
     * emberfield::io::HostCsr readSymmetricExample() {
     *     std::istringstream input(
     *         "%%MatrixMarket matrix coordinate real symmetric\n"
     *         "2 2 3\n"
     *         "1 1 4\n"
     *         "2 1 -1\n"
     *         "2 2 4\n");
     *     auto matrix = emberfield::io::readMatrixMarket(input);
     *     // 对角各保留一项，(2, 1) 记录同时填入 (1, 2)。
     *     return matrix;
     * }
     * @endcode
     */
    HostCsr readMatrixMarket(std::istream& input);
} // namespace emberfield::io
