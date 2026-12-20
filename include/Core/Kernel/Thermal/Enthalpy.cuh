/**
 * @file include/Core/Kernel/Thermal/Enthalpy.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现共享的主机与设备积分点焓差计算。
 *
 * @details 单点计算先按材料表达式断点划分温区，随后用有界的局部栈细分
 * 超出误差预算的求积面板。热容求值、区间平均值和误差计算在主机与设备上
 * 共享实现。CUDA 核函数将单点计算映射到批次下标，启动与同步由 Operator 完成。
 */
#pragma once
#include <Core/DataStructure/Thermal/Enthalpy.cuh>
#include <Core/Kernel/Expression/Evaluate.cuh>
#include <cfloat>

#ifdef __CUDACC__
#define EMBERFIELD_ENTHALPY_HD __host__ __device__
#else
#define EMBERFIELD_ENTHALPY_HD
#endif

namespace emberfield::thermal::detail {
    inline constexpr unsigned maxEnthalpyDepth = 12; //!< 单个表达式子区间的最大二分深度。
    inline constexpr unsigned maxEnthalpyPanels = 256; //!< 单次求积允许评估的非常值面板数。

    /**
     * @struct EnthalpyPanel
     * @brief 保存深度优先求积中的一个待处理面板。
     *
     * @details 面板始终属于同一显式分段或同一默认公式覆盖的空隙。
     * 每个子区间从深度零开始，两次压栈和一次出栈完成一次二分。
     * 沿一条递归路径展开时，每层最多保留一个尚未处理的兄弟面板，
     * 因此固定容量 maxEnthalpyDepth + 1 足以容纳待处理面板。
     */
    struct EnthalpyPanel {
        double lower; //!< 面板温区下端点，单位 K。
        double upper; //!< 面板温区上端点，单位 K，严格大于 lower。
        unsigned depth; //!< 自本段根面板开始的二分次数。
    };

    /*!
     * @brief 从已选中的公式取得一个温度的体积热容。
     *
     * @details 常数公式直接读取折叠结果，带指令的公式交给双端表达式解释器。
     * 调用方在分段阶段确定公式，面板内部取样时沿用该选择。公式结果通过检查后乘以
     * law.scale，再单独检查双精度换算结果。调用方仅在返回 ok 后使用 value。
     *
     * @param[in] law 包含有效程序及已检查的正有限换算乘数。
     * @param[in] code 已选中的整段指令范围或折叠常量。
     * @param[in] x 温度样本，单位 K，已由调用方确定有效范围。
     * @param[out] value 体积热容，单位 J/(m³·K)，换算阶段失败时也可能写入。
     * @retval EnthalpyStatus::ok 换算后的体积热容有限且为正。
     * @retval EnthalpyStatus::expressionError 解释执行失败或公式数值非有限。
     * @retval EnthalpyStatus::nonPositiveCapacity 公式返回的热容小于或等于零。
     * @retval EnthalpyStatus::numericalRange 换算后溢出或下溢至零。
     */
    EMBERFIELD_ENTHALPY_HD inline EnthalpyStatus readCapacity(const HeatCapacityLaw& law, expression::CodeRange code,
                                                              double x, double& value) {
        const auto sample = code.count == 0 ? expression::Result{expression::Status::ok, code.constant}
                                            : expression::interpret(law.program.instructions, code, x);
        if (sample.status != expression::Status::ok || !expression::finite(sample.value)) {
            return EnthalpyStatus::expressionError;
        }
        if (sample.value <= 0) {
            return EnthalpyStatus::nonPositiveCapacity;
        }
        value = sample.value * law.scale;
        return expression::finite(value) && value > 0 ? EnthalpyStatus::ok : EnthalpyStatus::numericalRange;
    }

    /*!
     * @brief 计算单个面板的热容平均值及其绝对误差估计。
     *
     * @details 采用 QUADPACK DQK21 的节点、权重和基于绝对偏差的误差修正。
     * Kronrod 的 21 个节点包含 Gauss 的全部 10 个节点，因此两条规则共用 21 个热容样本。
     *
     * @par 节点映射与归一化
     * 在面板中点两侧映射成对节点，要求各节点严格位于开区间内，且舍入后仍保持
     * 各侧的顺序。所有节点使用同一段公式，跨断点的积分由上层分割处理。
     * 样本以最大热容值归一化后进行加权求和，限制大幅值热容在求和中的中间范围。
     * 规则权重换算至区间平均值，最终用最大热容恢复量纲。
     *
     * @par 误差估计
     * 计算 Gauss 与 Kronrod 平均值的差，并用各节点对 Kronrod 平均值的加权
     * 绝对偏差修正误差。估计取此修正值与舍入误差下限中的较大值。
     * 返回的 error 与 mean 单位相同，由上层乘面板温宽换算为焓差误差。
     *
     * @param[in] law 已验证的热容定律。
     * @param[in] code 整个面板使用的公式。
     * @param[in] panel 当前温区。
     * @param[out] mean 面板平均热容。
     * @param[out] error 平均热容的绝对误差估计。
     * @return 面板求积状态。节点不可区分时返回 precisionLimit，求值失败时立即传递
     * readCapacity 的状态，恢复量纲后的平均值下溢至零时返回 numericalRange。
     */
    EMBERFIELD_ENTHALPY_HD inline EnthalpyStatus integratePanel(const HeatCapacityLaw& law, expression::CodeRange code,
                                                                EnthalpyPanel panel, double& mean, double& error) {
        constexpr double gaussWeights[5]{0.0666713443086881375935688093332, 0.149451349150594573410778935670,
                                         0.219086362515982043995530229163, 0.269266719309996355091226921569,
                                         0.295524224714752870173892994633};
        constexpr double kronrodAbscissas[11]{0.995657163025808080735527689003,
                                              0.973906528517171720077964012452,
                                              0.930157491355082260099120493509,
                                              0.865063366688984510732096688423,
                                              0.780817726586416897063717834683,
                                              0.679409568299024406234327360144,
                                              0.562757134668604683339000099276,
                                              0.433395394129247190992612093878,
                                              0.294392862701401813112255961089,
                                              0.148874338981631210884826001129,
                                              0.0};
        constexpr double kronrodWeights[11]{
            0.011694638867371874278064396062,  0.032558162307964727478818972831,  0.054755896574351996031381300244,
            0.0750396748109191952677043140919, 0.0931254545836976055350654650836, 0.109387158802297641899210405432,
            0.123491976262065851077795068796,  0.134709217311473325855805771707,  0.142775938577060080797094273138,
            0.147739104901338491374841515577,  0.149445554002916905664936468389};


        const double half = (panel.upper - panel.lower) * 0.5;
        const double center = panel.lower + half;
        double left[11], right[10];
        double lastLeft = panel.lower, lastRight = panel.upper;
        double magnitude = 0;
        for (unsigned i = 0; i < 11; ++i) {
            const double a = center - half * kronrodAbscissas[i];
            const double b = center + half * kronrodAbscissas[i];
            if (!(lastLeft < a && b < lastRight && (i == 10 || a < b))) {
                return EnthalpyStatus::precisionLimit;
            }
            if (const auto status = readCapacity(law, code, a, left[i]); status != EnthalpyStatus::ok) {
                return status;
            }
            magnitude = ::fmax(magnitude, left[i]);
            if (i < 10) {
                if (const auto status = readCapacity(law, code, b, right[i]); status != EnthalpyStatus::ok) {
                    return status;
                }
                magnitude = ::fmax(magnitude, right[i]);
            }
            lastLeft = a;
            lastRight = b;
        }

        const double middle = left[10] / magnitude;
        double kronrod = 0.5 * kronrodWeights[10] * middle;
        double gauss = 0;
        for (unsigned i = 0; i < 10; ++i) {
            left[i] /= magnitude;
            right[i] /= magnitude;
            const double pair = 0.5 * (left[i] + right[i]);
            kronrod += kronrodWeights[i] * pair;
            if (i % 2 == 1) {
                gauss += gaussWeights[i / 2] * pair;
            }
        }
        double deviation = 0.5 * kronrodWeights[10] * ::fabs(middle - kronrod);
        for (unsigned i = 0; i < 10; ++i) {
            deviation += 0.5 * kronrodWeights[i] * (::fabs(left[i] - kronrod) + ::fabs(right[i] - kronrod));
        }
        const double delta = ::fabs(kronrod - gauss);
        const double estimate =
            deviation > 0 && delta > 0 ? deviation * ::pow(::fmin(1.0, 200 * delta / deviation), 1.5) : delta;
        // 热容样本均为正，绝对值积分与 Kronrod 积分相同。
        mean = ::fmin(1.0, kronrod) * magnitude;
        error = ::fmax(estimate, 50 * DBL_EPSILON * kronrod) * magnitude;
        return mean > 0 ? EnthalpyStatus::ok : EnthalpyStatus::numericalRange;
    }

    /*!
     * @brief 以有序分段和有界深度优先栈计算带符号焓差。
     *
     * @details 检查标量与有效温区后，按分段右端点二分定位第一个可能相交的区间。
     * 同温路径按单点归属读取热容。不同温度时沿升序遍历显式区间及空隙，
     * 每个区间的一系列面板共享该区间选出的指令范围。
     *
     * @par 局部预算与全局累计
     * 将焓差预算除以总温宽，得到用于各面板平均热容误差的统一阈值，
     * 相当于按面板宽度分配焓差误差预算。满足阈值时以面板宽度占比累计均值和误差。
     * 未满足阈值时先压入右半段再压入左半段，使低温半段先执行。
     * 每段重置深度，单点的非常值面板计数贯穿全部分段。最后将均值和误差恢复到
     * 焓差量纲并检查整体结果。
     *
     * @par 失败定位
     * 任一面板失败即返回该面板的温度范围。温区检查和最终累计检查失败时返回
     * 整个请求区间。没有可供上层使用的部分焓差。
     *
     * @param[in] law 地址空间与执行端匹配的只读热容定律。
     * @param[in] input 两端温度和焓差绝对预算。
     * @pre 公式视图指向已准备的程序，分段有序且互不重叠。
     * @return 焓差、平均热容和误差估计，或首个失败状态。
     */
    EMBERFIELD_ENTHALPY_HD inline EnthalpyResult computeEnthalpy(const HeatCapacityLaw& law, EnthalpyInput input) {
        const double a = input.previousTemperature, b = input.temperature;
        if (!expression::finite(a) || !expression::finite(b) || !expression::finite(law.scale) || law.scale <= 0 ||
            !expression::finite(law.minimumTemperature) || !expression::finite(law.maximumTemperature) ||
            law.minimumTemperature < 0 || law.minimumTemperature >= law.maximumTemperature ||
            !expression::finite(input.absoluteTolerance) || input.absoluteTolerance <= 0) {
            return {EnthalpyStatus::invalidInput};
        }
        const double lower = ::fmin(a, b), upper = ::fmax(a, b);
        if (lower < law.minimumTemperature || upper > law.maximumTemperature) {
            return {EnthalpyStatus::temperatureOutOfRange, 0, 0, 0, lower, upper};
        }

        std::size_t first = 0, last = law.program.segmentCount;
        while (first < last) {
            const auto mid = first + (last - first) / 2;
            if (law.program.segments[mid].right <= lower) {
                first = mid + 1;
            }
            else {
                last = mid;
            }
        }
        if (a == b) {
            const auto code = first < law.program.segmentCount && law.program.segments[first].left <= a
                ? law.program.segments[first].code
                : law.program.fallback;
            double value = 0;
            const auto status = readCapacity(law, code, a, value);
            return {status, status == EnthalpyStatus::ok ? value : 0, 0, 0, a, a};
        }

        const double width = upper - lower;
        const double meanTolerance = input.absoluteTolerance / width;
        double mean = 0, error = 0;
        unsigned panels = 0;
        for (double left = lower; left < upper;) {
            auto code = law.program.fallback;
            double right = upper;
            if (first < law.program.segmentCount) {
                const auto& segment = law.program.segments[first];
                if (left < segment.left) {
                    right = ::fmin(upper, segment.left);
                }
                else {
                    code = segment.code;
                    right = ::fmin(upper, segment.right);
                    ++first;
                }
            }

            EnthalpyPanel pending[maxEnthalpyDepth + 1];
            unsigned size = 1;
            pending[0] = {left, right, 0};
            while (size > 0) {
                const auto panel = pending[--size];
                double value = 0, estimate = 0;
                if (code.count != 0 && panels == maxEnthalpyPanels) {
                    return {EnthalpyStatus::quadratureLimit, 0, 0, 0, panel.lower, panel.upper};
                }
                panels += code.count != 0;
                const auto status = code.count == 0 ? readCapacity(law, code, panel.lower, value)
                                                    : integratePanel(law, code, panel, value, estimate);
                if (status != EnthalpyStatus::ok) {
                    return {status, 0, 0, 0, panel.lower, panel.upper};
                }
                if (estimate <= meanTolerance) {
                    const double weight = (panel.upper - panel.lower) / width;
                    mean += weight * value;
                    error += weight * estimate;
                    continue;
                }
                if (panel.depth == maxEnthalpyDepth) {
                    return {EnthalpyStatus::quadratureLimit, 0, 0, 0, panel.lower, panel.upper};
                }
                const double middle = panel.lower + 0.5 * (panel.upper - panel.lower);
                if (!(panel.lower < middle && middle < panel.upper)) {
                    return {EnthalpyStatus::precisionLimit, 0, 0, 0, panel.lower, panel.upper};
                }
                pending[size++] = {middle, panel.upper, panel.depth + 1};
                pending[size++] = {panel.lower, middle, panel.depth + 1};
            }
            left = right;
        }

        const double difference = mean * (b - a);
        const double absoluteError = error * width;
        if (!expression::finite(mean) || !expression::finite(difference) || mean <= 0 || difference == 0) {
            return {EnthalpyStatus::numericalRange, 0, 0, 0, lower, upper};
        }
        if (!expression::finite(absoluteError) || absoluteError > input.absoluteTolerance) {
            return {EnthalpyStatus::quadratureLimit, 0, 0, 0, lower, upper};
        }
        return {EnthalpyStatus::ok, mean, difference, absoluteError, lower, upper};
    }
} // namespace emberfield::thermal::detail

#ifdef __CUDACC__
namespace emberfield::thermal {
    /*!
     * @brief 以网格步幅独立计算每个积分点。
     *
     * @details 每个线程从自己的全局下标开始，以整个网格的线程数为步长处理索引。
     * 每个下标仅写一次，各点使用自己的温度、程序视图和局部工作区，
     * 因此无需线程间同步。失败时写回本点状态并继续处理同一线程分配到的其他点。
     *
     * @param[in] laws 各点使用的设备材料视图。
     * @param[in] inputs 温度与预算数组。
     * @param[out] results 与输入同序的求积结果。
     * @param[in] count 积分点数。
     * @pre 三个数组在执行设备上至少覆盖 count 个元素。输出与输入及输入所借用的程序存储独立。
     */
    static __global__ void integrateEnthalpyKernel(const HeatCapacityLaw* laws, const EnthalpyInput* inputs,
                                                   EnthalpyResult* results, std::size_t count) {
        const auto first = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        const auto stride = std::size_t(gridDim.x) * blockDim.x;
        for (auto i = first; i < count; i += stride) {
            results[i] = detail::computeEnthalpy(laws[i], inputs[i]);
        }
    }
} // namespace emberfield::thermal
#endif

#undef EMBERFIELD_ENTHALPY_HD
