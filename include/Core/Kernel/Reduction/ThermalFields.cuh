/**
 * @file include/Core/Kernel/Reduction/ThermalFields.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现 P1 温度后处理和热量统计 kernel。
 *
 * @details 按点插值温度，按单元重建 P1 梯度及热流，按侧计算外向功率。
 * 向量求和先写每块部分和，区域统计在单块内合并极值、温度积分、储能与体积。
 * 区域体积可以来自独立数组或驻留在设备的单元样本。启动配置、缓冲区及结果检查由上层负责。
 */
/**
 * @namespace emberfield::kernels::fields
 * @brief 计算温度场及热量诊断所需的设备数据。
 */

#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <cmath>
#include <cstdint>

namespace emberfield::kernels::fields {
    using namespace thermal;

    /*!
     * @brief 按预先定位的自由度和权重重建测点温度。
     *
     * @details 每个线程处理一个采样点，根据 samples[i] 中的全局节点索引读取温度，
     * 按局部槽序将 weights_[a]*temperature[dofs_[a]] 累加到一个标量。
     * 网格末块超出 n 的线程直接返回。样本可以描述单个节点，也可以保存线性单纯形中的重心权重，
     * 最多访问四个有效自由度。各测点独立，输出沿用样本顺序。
     *
     * @param[in] samples 长度为 n 的设备采样描述，含 1 到 4 个自由度及对应权重。
     * @param[in] n 采样点数。
     * @param[in] temperature 按全局温度自由度编号存放的设备数组，单位 K。
     * @param[out] out 长度为 n 的设备测点温度数组，单位 K。
     * @pre 一维网格覆盖 n 项。调用方确认有效索引、非负有限权重及权重和。
     * @note 设备运算直接写出加权结果，输出的有限性由上层检查。
     */
    __global__ void interpolateKernel(const TemperatureSample* samples, std::size_t n, const double* temperature,
                                      double* out) {
        const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        double value = 0;
        for (unsigned a = 0; a < samples[i].count_; ++a) {
            value += samples[i].weights_[a] * temperature[samples[i].dofs_[a]];
        }
        out[i] = value;
    }

    /*!
     * @brief 重建线性单纯形上的温度梯度、温度极值、体积分及储能。
     *
     * @details 一个线程处理一个单元。二维三角形读取三个节点，三维四面体读取四个节点。
     * 每个样本包含全局自由度、按局部节点排列的三分量物理基函数梯度、
     * 物理体积 V 和单元体积热容 c_v。二维体积已计入厚度，基函数梯度的第三分量为零。
     *
     * @par 单元计算顺序
     * 1. 在局部结果中以正无穷和负无穷分别初始化温度最小值和最大值，其余数值置零。
     * 2. 按局部编号读取各节点温度 T_a，同时更新节点最值、以 T_a*V/(d+1) 累加温度积分，
     *    并将 T_a*grad(N_a) 的三个坐标分量累加到梯度。
     * 3. 将温度积分乘 c_v 得到单元储能，然后将结构写入 out[i]。
     *
     * P1 温度在单纯形内为仿射函数，因此单元内极值可以在顶点取得。
     * 每个形函数在单元上的积分为 V/(d+1)，所以积分由节点温度与物理体积确定。
     * 输出中梯度单位为 K/m，温度积分为 K·m³，储能为 J。
     * 热流分量此时仍是初始化值，可由 checkCellValues 根据热导率填入。
     * 固定维数下工作量随单元数线性增长。
     *
     * @param[in] cells 长度为 n 且与温度空间一致的设备单元样本。
     * @param[in] n 批内单元数。
     * @param[in] t 按全局自由度编号存放的节点温度，单位 K。
     * @param[out] out 长度为 n 的设备单元值数组。
     * @pre 一维网格覆盖 n 项。维数为 2 或 3，索引、物理体积及梯度布局已经验证。
     * @note 在依赖计算完成后，由调用方或后续设备核检查数值有限性。
     *
     * @see emberfield::kernels::fields::checkCellValues
     */
    __global__ void gradientKernel(const P1CellSample* cells, std::size_t n, const double* t, P1CellValue* out) {
        const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        const auto& c = cells[i];
        P1CellValue v{};
        v.minimum_ = INFINITY;
        v.maximum_ = -INFINITY;
        for (unsigned a = 0; a <= c.dimension_; ++a) {
            const double x = t[c.dofs_[a]];
            v.minimum_ = fmin(v.minimum_, x);
            v.maximum_ = fmax(v.maximum_, x);
            v.integral_ += x * c.volume_ / (c.dimension_ + 1);
            for (unsigned k = 0; k < 3; ++k) {
                v.gradient_[k] += x * c.gradients_[a * 3 + k];
            }
        }
        v.energy_ = v.integral_ * c.capacity_;
        out[i] = v;
    }

    /*!
     * @brief 按各向同性 Fourier 定律计算三分量热流密度。
     *
     * @details 每个线程读取一个单元的导热率 k[i]，将梯度的三个分量分别乘 -k[i]，
     * 以相同布局写入 q。负号表示热流沿温度下降方向。导热率以 W/(m·K) 表示，
     * 梯度以 K/m 表示时，结果为 W/m²。二维模型的厚度在其他积分环节处理。
     *
     * @param[in] g 长度为 3*n 的设备梯度，每单元连续存放三个坐标分量。
     * @param[in] k 长度为 n 的设备热导率，同单元顺序。
     * @param[in] n 单元数。
     * @param[out] q 长度为 3*n 的设备热流密度。
     * @pre 一维网格覆盖 n 项。缓冲区可由当前设备访问，调用方已验证梯度及正导热率。
     * @note 输出有限性由调用方在设备工作完成后检查。
     */
    __global__ void fluxKernel(const double* g, const double* k, std::size_t n, double* q) {
        auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < n) {
            for (int j = 0; j < 3; ++j) {
                q[i * 3 + j] = -k[i] * g[i * 3 + j];
            }
        }
    }

    /*!
     * @brief 由预积分样本与节点温度计算逐侧外向热功率。
     *
     * @details 一个线程处理一侧，先读取常数项，再按迹自由度顺序累加温度与
     * 预积分权重的乘积。热流样本可用常数项保存规定外流，对流样本的
     * 温度权重承载形函数的换热积分，常数项承载负的环境温度贡献。
     * 几何侧测度及二维厚度已由样本准备阶段计入，返回量为功率，单位 W。
     * 相邻侧即使共享节点，也只读取同一温度，分别输出各自的功率。
     *
     * @param[in] s 长度为 n 的设备边界样本，每侧最多三个迹自由度。
     * @param[in] n 边界侧样本数。
     * @param[in] t 按全局自由度编号存放的设备节点温度，单位 K。
     * @param[out] p 长度为 n 的设备逐侧功率数组，正值表示外流。
     * @pre 一维网格覆盖 n 项。样本计数和节点索引有效，输入与输出独立。
     * @note 每侧数值独立写入，上层在设备操作完成后验证其有限性。
     */
    __global__ void boundaryKernel(const BoundaryPowerSample* s, std::size_t n, const double* t, double* p) {
        auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        double v = s[i].constant_;
        for (unsigned a = 0; a < s[i].count_; ++a) {
            v += s[i].weights_[a] * t[s[i].dofs_[a]];
        }
        p[i] = v;
    }

    /*!
     * @brief 以固定的块内二叉树归约设备向量的部分和。
     *
     * @details 支持连续读和索引读，同一实现可用于第一次求部分和及第二次求总和。
     *
     * @par 线程内累加
     * 线程从 blockIdx.x*256+threadIdx.x 开始，以 gridDim.x*256 为间隔扫描逻辑序列。
     * ids 为空时顺次访问 x 的逻辑坐标，否则访问 x[ids[i]]。
     * 索引表中重复出现的自由度按出现次数贡献，未分到元素的线程提供加法单位元零。
     *
     * @par 块内规约及写回
     * 1. 每个线程把自己的和写入 cache[threadIdx.x]，通过块内屏障等待全部写入。
     * 2. 归约跨度依次为 128、64、32、16、8、4、2 和 1。线程号小于当前跨度的线程
     *    累加相距该跨度的相邻槽，随后所有线程进入块内屏障。
     * 3. 块首线程将 cache[0] 写入 partial[blockIdx.x]。各块的输出独立，可在全部完成后
     *    作为第二次调用的连续输入。第二次用一个块，输出一个总和。
     *
     * 设 B 为网格块数，总加法工作量为 O(n+B*256)。每块需要 256 个 double 的共享存储。
     * 设备结果的浮点舍入取决于线程内扫描及树形合并顺序，改变块数会改变相加次序。
     *
     * @param[in] x 源设备数值数组。
     * @param[in] ids 可选的长度为 n 的设备索引表，空指针表示读 x 的前 n 项。
     * @param[in] n 逻辑条目数。
     * @param[out] partial 可容纳每块一个结果的设备数组。
     * @pre 一维网格，每块恰为 256 个线程。索引有效，输入与部分和输出独立。
     * @note 调用方保证两次归约的依赖顺序，并在读取总和后检查有限性。
     *
     * @code{.cpp}
     * // 假设 n 和 blocks 为正，partial 与 total 已由调用方分配。
     * sumKernel<<<blocks, 256>>>(x, ids, n, partial);
     * sumKernel<<<1, 256>>>(partial, nullptr, blocks, total);
     * // 同一流中的第二次调用等待第一遍部分和，主机在同步后读取 total。
     * @endcode
     */
    __global__ void sumKernel(const double* x, const std::uint64_t* ids, std::size_t n, double* partial) {
        __shared__ double cache[256];
        double value = 0;
        for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
            value += x[ids ? ids[i] : i];
        }
        cache[threadIdx.x] = value;
        __syncthreads();
        for (unsigned s = 128; s; s /= 2) {
            if (threadIdx.x < s) {
                cache[threadIdx.x] += cache[threadIdx.x + s];
            }
            __syncthreads();
        }
        if (!threadIdx.x) {
            partial[blockIdx.x] = cache[0];
        }
    }

    /*!
     * @brief 使用同序体积数组将单元统计归约为一个区域结果。
     *
     * @details 单个线程块完成区域归约，逐单元读取已计算的温度最值、积分、储能及另行提供的物理体积。
     * 归约结果可用于温度极值、总储能及体积加权平均温度。
     *
     * @par 线程私有统计
     * 线程从自己的块内编号开始，以 256 为步长遍历单元。
     * 最小值和最大值分别从正无穷与负无穷开始，对本线程的单元极值使用 fmin 和 fmax。
     * 温度积分、储能、体积从零开始逐项累加。没有单元的线程仍写入这些单位元，参与后续同步。
     *
     * @par 共享内存合并
     * 各线程将五个字段写入共享内存并同步。以 128 为初始跨度逐次减半，
     * 低半区线程合并自己的槽和高半区对应槽。每一轮都等待全块完成，
     * 保证下一轮读取已经合并的统计。线程零最终写出唯一的 RegionStatistics。
     * 工作量为 O(n+256)，每块固定使用 256 个统计结构的共享空间。
     * 平均温度由调用方使用总温度积分除以总物理体积。
     *
     * @param[in] values 长度为 n 的设备单元统计。
     * @param[in] volumes 长度为 n 且与 values 同序的物理体积，二维已计入厚度。
     * @param[in] n 区域批内的单元数。
     * @param[out] result 容纳一个统计结构的设备地址。
     * @pre 使用一个含 256 个线程的一维块，参与计算的单元序列非空且数值有效。
     * @note 上层在设备完成后读取并检查结果，可对多个批次继续合并。
     *
     * @see emberfield::kernels::fields::regionDeviceKernel
     */
    __global__ void regionKernel(const P1CellValue* values, const double* volumes, std::size_t n,
                                 RegionStatistics* result) {
        __shared__ RegionStatistics shared[256];
        RegionStatistics s{INFINITY, -INFINITY, 0, 0, 0};
        for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
            s.minimum_ = fmin(s.minimum_, values[i].minimum_);
            s.maximum_ = fmax(s.maximum_, values[i].maximum_);
            s.integral_ += values[i].integral_;
            s.energy_ += values[i].energy_;
            s.volume_ += volumes[i];
        }
        shared[threadIdx.x] = s;
        __syncthreads();
        for (unsigned stride = 128; stride; stride /= 2) {
            if (threadIdx.x < stride) {
                auto& a = shared[threadIdx.x];
                const auto& b = shared[threadIdx.x + stride];
                a.minimum_ = fmin(a.minimum_, b.minimum_);
                a.maximum_ = fmax(a.maximum_, b.maximum_);
                a.integral_ += b.integral_;
                a.energy_ += b.energy_;
                a.volume_ += b.volume_;
            }
            __syncthreads();
        }
        if (!threadIdx.x) {
            *result = shared[0];
        }
    }

    /*!
     * @brief 检查 P1 单元值，并按需写入 Fourier 热流分量。
     *
     * @details 在梯度核之后启动，每个线程检查一个单元的温度最值、温度积分、储能
     * 及三个温度梯度分量。flux 开启时，逐分量计算 -conductivity_*gradient_[k]，
     * 写入同一结果结构的 flux_[k]，并检查该分量是否有限。flux 关闭时这些槽保留原值。
     *
     * @par 失败状态
     * 任一检查发现非有限值，使用 atomicExch 把共享 bad 置为 1。
     * 检查继续执行，且其他线程仍可写入自己的热流。因此 bad 为 1 时结果仍可能已被更新。
     * 重复使用状态时，调用方须在本次核执行前清零该标志。
     *
     * @param[in] cells 长度为 n 的设备单元样本，提供各单元的热导率。
     * @param[in,out] values 长度为 n 的设备重建结果，启用 flux 时覆盖热流字段。
     * @param[in] n 批内单元数。
     * @param[in] flux 是否由梯度和热导率生成并检查热流。
     * @param[in,out] bad 可写设备状态，发现任何非有限值时置为 1。
     * @pre 一维网格覆盖 n 项，梯度结果已经写入，样本与单元值一一对应。
     * @note 正常工作流在设备完成后回读一个状态字，再决定是否消费单元结果。
     */
    __global__ void checkCellValues(const P1CellSample* cells, P1CellValue* values, std::size_t n, bool flux,
                                    int* bad) {
        auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n) {
            return;
        }
        auto& v = values[i];
        if (!isfinite(v.minimum_) || !isfinite(v.maximum_) || !isfinite(v.integral_) || !isfinite(v.energy_)) {
            atomicExch(bad, 1);
        }
        for (int k = 0; k < 3; ++k) {
            if (!isfinite(v.gradient_[k])) {
                atomicExch(bad, 1);
            }
            if (flux) {
                v.flux_[k] = -cells[i].conductivity_ * v.gradient_[k];
                if (!isfinite(v.flux_[k])) {
                    atomicExch(bad, 1);
                }
            }
        }
    }

    /*!
     * @brief 直接使用驻留单元几何中的体积规约区域统计。
     *
     * @details 此路径与 regionKernel 使用相同的单块规约顺序，体积直接取
     * cells[i].volume_，可接续设备单元重建，复用已经上传的几何样本。
     * values 与 cells 应按同一批次、同一单元顺序提供。
     *
     * @par 归约顺序
     * 1. 线程按块内编号分配，以块宽为步长访问单元。各线程私有统计以
     *    正负无穷初始化温度最值，以零初始化温度积分、储能和体积。
     * 2. 用每个单元的 minimum_ 和 maximum_ 更新极值，另累加 integral_、energy_
     *    以及对应单元样本的物理体积。各线程将局部五元统计写入共享存储。
     * 3. 全块同步后以 128、64 至 1 的跨度合并，高半区的统计参与低半区对应项。
     *    每层结束后同步。最终由线程零写入一个区域结果。
     *
     * 上层可仅回读这一份统计并检查五项数值，再与其他批次结果合并。
     * 在区域跨多个批次时，极值分别取最小、最大，温度积分、储能和体积相加，
     * 最后以全区积分与体积计算平均温度。每次调用的工作量为 O(n+256)。
     *
     * @param[in] values 长度为 n 的设备单元值。
     * @param[in] cells 长度为 n 的对应设备单元样本，提供物理体积。
     * @param[in] n 批内单元数。
     * @param[out] result 容纳一个统计结构的设备地址。
     * @pre 使用一个含 256 个线程的一维块，单元序列非空且已经完成重建和数值检查。
     * @note 区域总量的有限性由调用方在读取结果时检查。
     *
     * @see emberfield::kernels::fields::regionKernel
     */
    __global__ void regionDeviceKernel(const P1CellValue* values, const P1CellSample* cells, std::size_t n,
                                       RegionStatistics* result) {
        __shared__ RegionStatistics shared[256];
        RegionStatistics s{INFINITY, -INFINITY, 0, 0, 0};
        for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
            s.minimum_ = fmin(s.minimum_, values[i].minimum_);
            s.maximum_ = fmax(s.maximum_, values[i].maximum_);
            s.integral_ += values[i].integral_;
            s.energy_ += values[i].energy_;
            s.volume_ += cells[i].volume_;
        }
        shared[threadIdx.x] = s;
        __syncthreads();
        for (unsigned stride = 128; stride; stride /= 2) {
            if (threadIdx.x < stride) {
                auto& a = shared[threadIdx.x];
                const auto& b = shared[threadIdx.x + stride];
                a.minimum_ = fmin(a.minimum_, b.minimum_);
                a.maximum_ = fmax(a.maximum_, b.maximum_);
                a.integral_ += b.integral_;
                a.energy_ += b.energy_;
                a.volume_ += b.volume_;
            }
            __syncthreads();
        }
        if (!threadIdx.x) {
            *result = shared[0];
        }
    }
} // namespace emberfield::kernels::fields
