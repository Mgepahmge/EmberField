/**
 * @file include/Core/Kernel/Sparse/Fsai.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 构造固定一跳模式的 FSAI 因子。
 *
 * @details 计数 kernel 按行生成压缩模式的长度，由调用方扫描成 CSR 偏移。
 * 构造 kernel 消费该偏移，从每行一跳邻居中筛选模式，协作分解局部主子矩阵，
 * 并将逆因子的一行写入对应 CSR 段。两步共享对输入行的排序和零项处理约定。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/Kernel/Sparse/CsrIndex.cuh>
#include <cfloat>
#include <cmath>

/**
 * @namespace emberfield::kernels::fsai
 * @brief 实现模式计数、局部子矩阵提取和逐行因子构造的设备计算。
 *
 * @details 缓冲区、启动形状与状态字由调用方准备。因子各行独立形成，
 * 每个 warp 用固定大小的共享数组保存当前行的模式和局部稠密系数。
 */
namespace emberfield::kernels::fsai {
    inline constexpr int maxWidth = 16; //!< 含对角项的最大因子行宽。
    inline constexpr int warpsPerBlock = 4; //!< 每个构造线程块内的 warp 数。

    /*!
     * @brief 按列号在指定 CSR 行中查找系数。
     *
     * @details 从行偏移取得半开区间，再对列索引执行二分下界查找。
     * 规范 CSR 中每个坐标至多存储一次，查找成本随该行存储项数对数增长。
     *
     * @tparam T 系数精度，支持 float 和 double。
     * @param[in] offsets 设备 CSR 行偏移。
     * @param[in] columns 设备 CSR 列索引，行内严格递增。
     * @param[in] values 与 columns 逐项对应的设备系数。
     * @param[in] wide 为真时读取有符号 64 位索引，否则读取有符号 32 位索引。
     * @param[in] row 待查坐标的零基行号。
     * @param[in] column 待查坐标的零基列号。
     * @pre 输入数组均有效，row、column 在矩阵范围内。
     * @return 存在时返回存储系数，缺失时返回 T(0)。
     */
    template <linalg::Scalar T>
    __device__ T entry(const void* offsets, const void* columns, const T* values, bool wide, int row, int column) {
        using sparse::indexAt;
        auto first = indexAt(offsets, row, wide);
        const auto end = indexAt(offsets, row + 1, wide);
        auto last = end;
        while (first < last) {
            const auto middle = first + (last - first) / 2;
            if (indexAt(columns, middle, wide) < static_cast<std::size_t>(column)) {
                first = middle + 1;
            }
            else {
                last = middle;
            }
        }
        return first < end && indexAt(columns, first, wide) == static_cast<std::size_t>(column) ? values[first] : T(0);
    }

    /*!
     * @brief 统计每行的截断模式长度并写入扫描哨兵。
     *
     * @details 每个线程以网格跨度遍历自己负责的行。计数从对角的 1 开始，
     * 再累加严格下三角的非零存储项，遇到对角或上三角列号、达到宽度上限或读到行末即停止。
     * 因此每行计数为 1 加上非零下三角项数与 width - 1 的较小值。
     * 网格首线程写入 counts[rows] = 0，使 n + 1 项排他扫描的末项成为因子存储总量。
     *
     * @tparam T 用来判断零项的实数精度。
     * @param[in] rows 矩阵阶数。
     * @param[in] width 因子行宽上限，含对角。
     * @param[in] offsets 长度为 rows + 1 的设备 CSR 行偏移。
     * @param[in] columns 设备 CSR 列索引，行内严格递增。
     * @param[in] values 与列索引对应的设备系数。显式零不计入邻居。
     * @param[in] wide 为真时两个索引数组均为有符号 64 位，否则均为有符号 32 位。
     * @param[out] counts 独立的设备数组，长度为 rows + 1。
     * @pre 矩阵非空，width 在 1 至 maxWidth 内，输入有效。使用一维网格和一维线程块启动。
     */
    template <linalg::Scalar T>
    __global__ void countPattern(int rows, int width, const void* offsets, const void* columns, const T* values,
                                 bool wide, int* counts) {
        using sparse::indexAt;
        for (std::size_t row = blockIdx.x * blockDim.x + threadIdx.x; row < static_cast<std::size_t>(rows);
             row += std::size_t(gridDim.x) * blockDim.x) {
            int count = 1;
            for (auto j = indexAt(offsets, row, wide), end = indexAt(offsets, row + 1, wide);
                 j < end && count < width && indexAt(columns, j, wide) < row; ++j) {
                count += values[j] != T(0);
            }
            counts[row] = count;
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            counts[rows] = 0;
        }
    }

    /*!
     * @brief 为指定因子行选择最强的一跳下三角邻居。
     *
     * @details 目标权重为 |A_ij| / sqrt(A_ii A_jj)。同一行的 1/sqrt(A_ii) 是公共因子，
     * 因此只用绝对系数与第 j 项逆对角平方根的乘积进行排序。扫描按列号递增，
     * 新候选只有严格强于已选项时才排在其前面，所以同分时优先小列号。
     *
     * 先维持最多 neighbors 项的强度序列，再按列号升序重排入选列，最后追加行号作为对角。
     * 单线程选择使用固定容量的分数暂存。neighbors 为零时直接写入对角索引。
     *
     * @tparam T 输入系数及正对角倒数的精度。
     * @param[in] row 要构造的因子行号。
     * @param[in] neighbors 应保留的严格下三角邻居数，来自对应行的扫描长度减一。
     * @param[in] offsets 规范设备 CSR 行偏移。
     * @param[in] columns 设备 CSR 列索引，行内严格递增。
     * @param[in] values 与 columns 对应的有限系数数组。
     * @param[in] inverse 输入矩阵的有限正对角倒数，按列号读取。
     * @param[in] wide 为真时两个索引数组均为有符号 64 位，否则均为有符号 32 位。
     * @param[out] pattern 至少容纳 neighbors + 1 个索引的独占暂存。
     * @pre neighbors 在 0 至 maxWidth - 1 内，且本行确实有足够的非零下三角项。
     */
    template <linalg::Scalar T>
    __device__ void selectPattern(int row, int neighbors, const void* offsets, const void* columns, const T* values,
                                  const T* inverse, bool wide, int* pattern) {
        using sparse::indexAt;
        if (neighbors == 0) {
            pattern[0] = row;
            return;
        }
        double scores[maxWidth - 1];
        int count = 0;
        for (auto j = indexAt(offsets, row, wide), end = indexAt(offsets, row + 1, wide);
             j < end && indexAt(columns, j, wide) < static_cast<std::size_t>(row); ++j) {
            if (values[j] == T(0)) {
                continue;
            }
            const int column = static_cast<int>(indexAt(columns, j, wide));
            // 对同一行，sqrt(inverse[row]) 是公共因子。相同权重保留较小列号。
            const double score = fabs(static_cast<double>(values[j])) * sqrt(static_cast<double>(inverse[column]));
            int slot = count;
            while (slot > 0 && score > scores[slot - 1]) {
                --slot;
            }
            if (slot < neighbors) {
                count = min(count + 1, neighbors);
                for (int k = count - 1; k > slot; --k) {
                    pattern[k] = pattern[k - 1];
                    scores[k] = scores[k - 1];
                }
                pattern[slot] = column;
                scores[slot] = score;
            }
        }
        for (int k = 1; k < neighbors; ++k) {
            const int column = pattern[k];
            int j = k;
            while (j > 0 && pattern[j - 1] > column) {
                pattern[j] = pattern[j - 1];
                --j;
            }
            pattern[j] = column;
        }
        pattern[neighbors] = row;
    }

    /*!
     * @brief 每个 warp 构造一行因子，复用按 warp 分配的共享暂存。
     *
     * @details 每个 warp 依次处理按 warp 网格跨度分配的行。各 warp 拥有独立的列号与稠密暂存，
     * 稠密数组通过 factor[局部列号][局部行号] 访问下三角，末维额外保留一个元素以调整共享内存跨度。
     * 行间只共享状态字，各自的 CSR 输出区间由已扫描的偏移分隔。
     *
     * @par 行内构造
     * 1. lane 0 选择并排序模式，随后由有效 lane 各负责局部主子矩阵的一行，
     *    通过 CSR 二分查找装入下三角。缺失系数填零。
     * 2. 逐主元分解局部矩阵。各 lane 一致地检查主元是否有限且为正，
     *    再并行归一化当前列和更新尾部下三角。每步以 warp 同步保护共享数据。
     * 3. 以最后一个单位向量为右端，从末项回代 Lᵀg = e_last。
     *    每个已求出的分量通过 shuffle 广播，较低编号的 lane 用它更新各自的剩余右端。
     *    最后按原 CSR 列号将 g 写回该行。分解与回代均使用 double。
     *
     * @par 状态与输出有效性
     * 非有限或非正主元、不可表示的结果，或转换后非正的对角因子均将 status 置 1。
     * 此时某些行或条目可能已写入。调用方应在检查状态后整体接受或丢弃候选因子。
     *
     * @tparam T 原矩阵、逆对角和最终因子系数的精度。
     * @param[in] rows 方阵阶数。
     * @param[in] offsets 规范设备 CSR 的行偏移。
     * @param[in] columns 设备 CSR 列索引，行内严格递增。
     * @param[in] values 设备 CSR 有限系数。
     * @param[in] inverse 按原矩阵行号存储的有限正对角倒数。
     * @param[in] wide 为真时输入索引为有符号 64 位，否则为有符号 32 位。输出索引固定为 int。
     * @param[in] factorOffsets 由本矩阵的模式计数扫描得到的 rows + 1 项因子行偏移。
     * @param[out] factorColumns 因子列索引，容量为 factorOffsets[rows]。
     * @param[out] factorValues 因子数值，容量为 factorOffsets[rows]。
     * @param[in,out] status 已置零的设备状态字。失败时原子写入 1。
     * @pre 使用一维网格及恰为 warpsPerBlock × 32 个线程的一维线程块。
     * @pre 行宽在 1 至 maxWidth 内，全部输入已就绪，输入、因子输出和状态存储互不交叠。
     */
    template <linalg::Scalar T>
    __global__ void buildFactor(int rows, const void* offsets, const void* columns, const T* values, const T* inverse,
                                bool wide, const int* factorOffsets, int* factorColumns, T* factorValues, int* status) {
        __shared__ int patterns[warpsPerBlock][maxWidth];
        __shared__ double lower[warpsPerBlock][maxWidth][maxWidth + 1];
        const int warp = threadIdx.x / 32;
        const int lane = threadIdx.x % 32;
        auto& pattern = patterns[warp];
        auto& factor = lower[warp];
        constexpr unsigned fullWarp = 0xffffffffu;
        for (std::size_t row = std::size_t(blockIdx.x) * warpsPerBlock + warp; row < static_cast<std::size_t>(rows);
             row += std::size_t(gridDim.x) * warpsPerBlock) {
            const int start = factorOffsets[row];
            const int size = factorOffsets[row + 1] - start;
            if (lane == 0) {
                selectPattern(static_cast<int>(row), size - 1, offsets, columns, values, inverse, wide, pattern);
            }
            __syncwarp();
            if (lane < size) {
                for (int j = 0; j <= lane; ++j) {
                    factor[j][lane] = entry(offsets, columns, values, wide, pattern[lane], pattern[j]);
                }
            }
            __syncwarp();
            bool valid = true;
            for (int pivot = 0; pivot < size; ++pivot) {
                const double diagonal = factor[pivot][pivot];
                __syncwarp();
                if (!(diagonal > 0) || !isfinite(diagonal)) {
                    valid = false;
                    break;
                }
                const double root = sqrt(diagonal);
                if (lane >= pivot && lane < size) {
                    factor[pivot][lane] /= root;
                }
                __syncwarp();
                if (lane > pivot && lane < size) {
                    for (int j = pivot + 1; j <= lane; ++j) {
                        factor[j][lane] -= factor[pivot][lane] * factor[pivot][j];
                    }
                }
                __syncwarp();
            }
            if (!valid) {
                if (lane == 0) {
                    atomicExch(status, 1);
                }
                continue;
            }
            double rhs = lane == size - 1 ? 1.0 : 0.0;
            for (int pivot = size - 1; pivot >= 0; --pivot) {
                const double solved = __shfl_sync(fullWarp, lane == pivot ? rhs / factor[pivot][pivot] : 0.0, pivot);
                if (lane < pivot) {
                    rhs -= factor[lane][pivot] * solved;
                }
                if (lane == pivot) {
                    constexpr double limit = std::same_as<T, float> ? FLT_MAX : DBL_MAX;
                    if (!isfinite(solved) || fabs(solved) > limit ||
                        (lane == size - 1 && !(static_cast<T>(solved) > T(0)))) {
                        atomicExch(status, 1);
                    }
                    else {
                        factorColumns[start + lane] = pattern[lane];
                        factorValues[start + lane] = static_cast<T>(solved);
                    }
                }
            }
            __syncwarp();
        }
    }
} // namespace emberfield::kernels::fsai
