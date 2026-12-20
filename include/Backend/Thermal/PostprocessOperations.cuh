/**
 * @file include/Backend/Thermal/PostprocessOperations.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供温度探针、单元场与区域统计接口。
 *
 * @details 独立调用返回主机结果。固定样本场景可用有界工作区复用设备批资源，并按需回读单元值或区域统计。
 */
#pragma once
#include <Core/DataStructure/Storage/Vector.cuh>
#include <Core/DataStructure/Thermal/Samples.cuh>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace emberfield::thermal {


    /*!
     * @brief 重建 P1 单元温度梯度及积分量。
     *
     * @details
     * 把主机单元样本上传，按局部自由度读取温度并计算梯度、节点极值、温度体积分和储热量。结果按输入顺序回读。热流密度可单独由
     * Fourier 接口计算。
     *
     * @par 设备计算与返回内容
     * 按样本验证单元维数、有效自由度编号、体积及梯度数据后上传样本。
     * 单元温度梯度由各节点温度乘对应基函数梯度后相加。温度体积分用节点平均值乘物理体积，
     * 储热量再乘该单元体热容。该路径的热流字段保持初始化值，需要热流时可调用 applyFourierLaw()。
     * 结果完成回读及有限性校验后交付。
     *
     * @param[in] cells 二维三角形或三维四面体的 P1 样本。
     * @param[in] temperature 以全局自由度编号排列的温度，单位 K。
     * @pre 温度向量使用当前设备的全局存储，外部写入已经完成。
     * @return 主机单元值数组。空样本返回空数组。
     * @throws std::invalid_argument 单元维数、体积、自由度编号或设备存储不合要求。
     * @throws std::overflow_error 梯度数据或计算结果非有限。
     * @throws CudaError 设备运算或传输失败。
     */
    std::vector<P1CellValue> evaluateP1Gradient(std::span<const P1CellSample> cells, const Vector<double>& temperature);
    /*!
     * @brief 计算各向同性 Fourier 热流密度。
     *
     * @details 在设备上逐项按 -k 乘以三个梯度分量，再回读主机数组。二维厚度用于功率积分，热流密度本身以单位面积计。
     *
     * @par 温度梯度到热流
     * 梯度及导热率按相同单元顺序传入，导热率须与产生各梯度的物理区域对应。
     * 负号使热流沿降温方向。返回三分量可供场输出，边界总功率还需在相应边界上按模型取积分。
     *
     * @param[in] gradients 三分量梯度，单位 K/m。
     * @param[in] conductivity 同序正有限导热率，单位 W/(m·K)。
     * @pre 当前设备可用于分配和执行。
     * @return 同序热流密度，单位 W/m²。两数组均空时返回空数组。
     * @throws std::invalid_argument 样本数不等或导热率非正。
     * @throws std::overflow_error 输入或输出非有限。
     * @throws CudaError 设备运算或传输失败。
     */
    std::vector<std::array<double, 3>> applyFourierLaw(std::span<const std::array<double, 3>> gradients,
                                                       std::span<const double> conductivity);

    /*!
     * @brief 求值一批边界侧的外向功率。
     *
     * @details
     * 以样本常数项加上各迹自由度温度与已积分权重的乘积和。正结果表示能量流出。规定外向通量可仅给常数项，对流样本通过温度项及环境常数项共同表示。
     *
     * @par 与系统载荷的符号关系
     * 对流样本的权重乘设备温度后与环境常数项合成外向功率。
     * 外向功率与局部边界载荷对右端的贡献采用各自的符号约定。
     * 样本已携带积分权重，入口只计算线性组合，并按样本顺序回读经有限性检查的功率。
     *
     * @param[in] samples 按侧排列的已积分功率样本，每项最多引用三个自由度。
     * @param[in] temperature 全局温度，单位 K。
     * @pre 温度向量使用当前设备的全局存储，外部写入已经完成。
     * @return 逐侧主机功率，单位 W。空样本返回空数组。
     * @throws std::invalid_argument 自由度编号、迹项数或设备存储非法。
     * @throws std::overflow_error 系数或结果非有限。
     * @throws CudaError 设备运算或传输失败。
     */
    std::vector<double> integrateBoundaryPowerBatch(std::span<const BoundaryPowerSample> samples,
                                                    const Vector<double>& temperature);
    /*!
     * @brief 在设备上对全部或选定分量求和。
     *
     * @details 先做分块规约，再对部分和归约并回读一个值。选定编号按出现次数参与求和，重复编号重复计入。
     *
     * @par 选择与回读
     * 传入索引时，先检查每个索引再上传，规约按索引读取向量。空索引直接沿连续数组规约。
     * 两阶段结果只将最终标量回读。可用于对约束自由度的离散反力求和。
     *
     * @param[in] values 当前设备的全局向量。
     * @param[in] selected 零基索引序列。空序列表示使用全部分量。
     * @pre 向量外部写入已完成。
     * @return 主机和。空向量的全量和为零。
     * @throws std::invalid_argument 选择索引越界或存储不符合要求。
     * @throws std::overflow_error 归约结果非有限。
     * @throws CudaError 设备运算或传输失败。
     */
    double sumValues(const Vector<double>& values, std::span<const std::uint64_t> selected = {});

    /*!
     * @brief 由主机单元数据计算区域统计。
     *
     * @details
     * 上传两组同序数据，在设备上合并温度极值并对温度体积分、储热量和体积求和。需要平均温度时以总积分除以总体积。
     *
     * @par 规约与体积平均
     * 每个单元的温度最小值和最大值分别参与区域极值，温度积分、储热量和体积独立相加。
     * 调用方分批处理时，可用同样规则合并各区间结果。最后以总温度积分除以总体积，
     * 即可在单元体积不相等的情况下得到体积平均温度。
     *
     * @param[in] values 非空的同区单元值。
     * @param[in] volumes 各单元正有限物理体积，单位 m³，二维体积已包含厚度。
     * @pre 两数组使用同一单元顺序。
     * @return 区域温度极值、体积分、储热量和总体积。
     * @throws std::invalid_argument 输入为空、尺寸不等或体积非正。
     * @throws std::overflow_error 参与规约的值或结果非有限。
     * @throws CudaError 设备运算或传输失败。
     */
    RegionStatistics reduceRegion(std::span<const P1CellValue> values, std::span<const double> volumes);

    /*!
     * @brief 从设备温度向量求值一批探针。
     *
     * @details 逐样本收集有效自由度，以对应权重加权并仅回读探针标量。每样本使用 1 至 4 项，权重为有限非负值，权重和与 1
     * 的差不超过 double 机器精度的 128 倍。
     *
     * @par 探针布局与复用
     * 节点探针可用一个自由度及单位权重，单纯形内探针可用定位阶段给出的重心权重。
     * 只读取每个样本有效项，输入探针的排列决定主机输出顺序。每次调用上传样本与权重，
     * 直接从当前设备的全局温度向量取值，回读经有限性检查的逐探针结果。
     *
     * @param[in] samples 按探针顺序排列的编号与权重。
     * @param[in] temperature 全局温度，单位 K。
     * @pre 温度向量使用当前设备的全局存储，外部写入已经完成。
     * @return 按探针顺序排列的温度，空样本返回空数组。
     * @throws std::invalid_argument 布局、编号、权重或设备存储不符合要求。
     * @throws std::overflow_error 插值结果非有限。
     * @throws CudaError 设备运算或传输失败。
     */
    std::vector<double> interpolateTemperature(std::span<const TemperatureSample> samples,
                                               const Vector<double>& temperature);
} // namespace emberfield::thermal

/**
 * @brief 后处理专用的有界设备执行组件，不改变独立主机适配接口。
 */
namespace emberfield::thermal::detail {
    /**
     * @class emberfield::thermal::detail::P1PostprocessWorkspace
     * @brief 为固定 P1 样本序列复用设备输入、单元输出和区域规约空间。
     *
     * @details 构造借用主机样本并在当前设备准备有界批缓冲区。样本可放入静态缓存预算时，
     * 一次上传全部样本。超出该预算时按调用切片上传至固定容量的输入缓冲，批容量不随缓存策略改变。
     * 两种路径均保留主机样本以便逐批校验，调用方须保持样本存储和内容在工作区寿命内稳定。
     *
     * @par 结果与复用
     * fields() 连续重建梯度和热流密度，返回同序主机单元值。region() 在设备上规约该切片，
     * 仅返回一份统计。每次调用复用设备中间数组，可以接受同设备的新温度场。
     * 失败后工作缓存可能已更新。同一实例按顺序调用，返回的主机结果可独立保存。
     *
     *
     * @par 使用示例
     * 调用方持有非空样本，温度已准备在当前设备。零缓存预算选择分批上传路径。
     * @code{.cpp}
     * #include <Backend/Thermal/PostprocessOperations.cuh>
     * #include <algorithm>
     *
     * emberfield::thermal::RegionStatistics summarizeRegion(
     *     std::span<const emberfield::thermal::P1CellSample> cells,
     *     const emberfield::Vector<double>& temperature) {
     *     // cells 至少包含两项。
     *     const auto firstCount = cells.size() / 2;
     *     const auto secondCount = cells.size() - firstCount;
     *     emberfield::thermal::detail::P1PostprocessWorkspace workspace(cells, secondCount, 0);
     *     const auto first = workspace.region(0, firstCount, temperature);
     *     const auto second = workspace.region(firstCount, secondCount, temperature);
     *     return {std::min(first.minimum_, second.minimum_), std::max(first.maximum_, second.maximum_),
     *             first.integral_ + second.integral_, first.energy_ + second.energy_, first.volume_ + second.volume_};
     * }
     * @endcode
     */
    class P1PostprocessWorkspace {
    public:
        /*!
         * @brief 建立固定样本的批处理资源。
         *
         * @details 分配输入、中间结果、状态和规约空间，再按静态缓存预算决定是否上传全部样本。
         *
         * @par 缓存预算
         * batchCapacity 决定通用输入及单元输出缓冲的容量。cacheBytes 用于判断全部静态样本是否可另行常驻，
         * 工作区固定分配的输入、结果和状态缓冲另计。超出常驻预算时，构造保留主机借用，由后续调用逐批上传。
         *
         * @param[in] samples 借用到工作区销毁的主机样本序列。
         * @param[in] batchCapacity 每次允许处理的最大实体数，须为正。
         * @param[in] cacheBytes 静态样本常驻预算，单位字节，零时按切片上传。
         * @pre 当前设备可用于后处理，样本存储和内容保持稳定。
         * @throws std::invalid_argument 批容量为零。
         * @throws CudaError 设备分配或静态上传失败。
         */
        P1PostprocessWorkspace(std::span<const P1CellSample> samples, std::size_t batchCapacity,
                               std::size_t cacheBytes);
        /*!
         * @brief 释放工作区持有的设备缓冲。
         */
        ~P1PostprocessWorkspace() noexcept;
        P1PostprocessWorkspace(const P1PostprocessWorkspace&) = delete; //!< 独占批资源。
        P1PostprocessWorkspace& operator=(const P1PostprocessWorkspace&) = delete; //!< 不复制。
        /*!
         * @brief 计算一个样本切片的完整场结果。
         *
         * @details 检查局部自由度及导热率，重建各单元梯度、积分量和 Fourier 热流密度。最终回读这一批单元值。
         *
         * @par 样本与设备执行
         * 先在主机校验切片，包括单元维数、体积、有效自由度、梯度和正有限导热率。
         * 设备输入取常驻样本子区间，或者由缓冲区接收本批上传。随后连续执行梯度及 Fourier 求值，
         * 读取数值状态后回读单元数组。返回顺序与切片一致，可在工作区处理下一批后继续使用。
         *
         * @param[in] first 零基起始样本位置。
         * @param[in] count 非零切片长度，须在样本范围内且不超过批容量。
         * @param[in] temperature 当前设备的全局温度向量。
         * @pre 温度向量使用当前设备的全局存储，外部写入已经完成。 当前设备也须与工作区设备一致，同一实例串行调用。
         * @return 按切片顺序排列的独立主机单元值。
         * @throws std::invalid_argument 切片、样本形状、自由度或设备不符合要求。
         * @throws std::overflow_error 所用输入或结果非有限。
         * @throws CudaError 设备计算、状态回读或传输失败。
         */
        std::vector<P1CellValue> fields(std::size_t first, std::size_t count, const Vector<double>& temperature);
        /*!
         * @brief 计算一个样本切片的区域统计。
         *
         * @details 按同一批容量规则重建单元积分量，在设备合并极值及积分，不计算热流密度。只回读统计。
         *
         * @par 规约结果
         * 使用与字段路径相同的切片校验和设备样本选择。重建后直接在设备规约极值、温度积分、
         * 储热量和体积，只回读一个区域统计对象。此路径不使用导热率。
         * 调用方可顺序处理多个切片，合并极值及可加项后再求整个区域的平均温度。
         *
         * @param[in] first 零基起始样本位置。
         * @param[in] count 非零切片长度，须在样本范围内且不超过批容量。
         * @param[in] temperature 当前设备的全局温度向量。
         * @pre 温度向量使用当前设备的全局存储，外部写入已经完成。 当前设备也须与工作区设备一致，同一实例串行调用。
         * @return 本切片的区域温度极值、积分、储能和体积。
         * @throws std::invalid_argument 切片、样本形状、自由度或设备不符合要求。
         * @throws std::overflow_error 所用输入或结果非有限。
         * @throws CudaError 设备计算、状态回读或传输失败。
         */
        RegionStatistics region(std::size_t first, std::size_t count, const Vector<double>& temperature);

    private:
        struct Impl; //!< 静态样本借用、设备输入/输出/状态。
        std::unique_ptr<Impl> impl_; //!< 独占执行状态。
    };
} // namespace emberfield::thermal::detail
