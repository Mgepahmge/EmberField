/**
 * @file include/Backend/Case/GpuPreparation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 从热算例准备上下文生成设备端体单元和自然边界积分批。
 *
 * @details
 * 本层把活动行、自然项及原定义下标转换为积分表、材料样本和时刻参数。局部矩阵与载荷由热算子计算并留在设备上，供同源的全局组装使用。
 */
#pragma once
#include <Backend/Case/Preparation.cuh>
#include <Backend/Thermal/GpuElementOperations.cuh>

namespace emberfield::problem {
    class EvaluatedThermalState;
    class GpuThermalCellTerms;
    class GpuThermalBoundaryTerms;
    /*!
     * @brief 批量生成导热刚度、瞬态容量和体源载荷。
     *
     * @details
     * 先检查快照身份和批预算。二维按每实体 18 个标量、三维按 48
     * 个标量预检平坦数组容量，再按请求顺序构造二次物理积分表并上传。沿单元的材料映射从主机
     * 读取直接给定或已折叠的导热系数。瞬态还按材料的热容表示读取或计算体积热容。
     * 二维贡献乘厚度，三维使用单位尺度。
     *
     * 沿单元的压缩源关联取常量值或对应快照值，积分并在设备端累加。空源行形成零载荷。输出保持输入顺序，矩阵和向量的局部编号与该活动行的空间映射一致。
     *
     * @par 主机准备与设备结果
     *
     * 活动行可以由上层按需选择，工厂按请求序依次取得物理积分表及每个实体的积分点样本。
     * 材料系数在同一单元内按常量填充，设备只接收数值样本。源的各项分别按源定义索引取值。
     * 设备批仅保有数值和来源序列，调用者据
     * cellRows() 关联全局模板。若使用通用组装的连续模板散入接口，批选择也应为相应的连续活动行。
     *
     * @param[in] prepared 借用的联合准备对象。
     * @param[in] cellRows 非空的零基活动行序列，按所需输出顺序排列。
     * @param[in] limits 批实体数与单个平坦数组的标量数上限。
     * @param[in] state 可选快照，所属计划须引用同一个 prepared。省略时所查体源须均为常量。
     * @return 拥有设备积分结果及活动行副本的批对象。
     * @throws std::invalid_argument 输入为空、限额为零、快照错配或缺少时变值。
     * @throws std::length_error 请求超过批预算。
     * @throws std::out_of_range 活动行越界。
     * @throws fem::EvaluationError 几何、物性或积分值无效。
     * @throws CudaError 设备分配、传输或执行失败。
     * @see GpuThermalCellTerms
     */
    [[nodiscard]] GpuThermalCellTerms evaluateCellBatch(const PreparedThermalCase& prepared,
                                                        std::span<const std::size_t> cellRows,
                                                        thermal::GpuBatchLimits limits = {},
                                                        const EvaluatedThermalState* state = nullptr);
    /*!
     * @brief 批量积分同类自然边界的局部贡献。
     *
     * @details
     * 预算预检按二维每项 4 个标量或三维每项 9
     * 个标量执行。首项决定批类型，后续项须同为外向热流或同为对流。构造二次侧积分表时核对活动母单元、局部侧和迹编号序列。参数按原边界定义下标取样，尺度为二维厚度或三维单位尺度。
     *
     * 热流批产生符号按外向热流约定取负的载荷，对流批产生配对的矩阵和环境温度载荷。两类结果的批下标都对应输入自然项顺序，局部条目沿条件关联中的迹自由度排列。
     *
     * @par 多类边界与批次切分
     *
     * 边界类型是按原定义判定的。上层遍历自然项时，可按类型把相邻索引切成多个批次，再对每批使用对应的变体分支。自然项顺序与拓扑侧顺序关联，同一侧有多个自然项时，每条贡献仍须用自己的定义取样。
     *
     * @param[in] prepared 借用的联合准备对象。
     * @param[in] naturalTermIndices 非空的同类自然项索引序列。
     * @param[in] limits 批实体与标量上限。
     * @param[in] state 同源时刻快照。省略时各项使用的参数须均为常量。
     * @return 拥有设备贡献及来源自然项索引副本的批对象。
     * @throws std::invalid_argument 空批、零限额、条件类型混用或快照不满足取样要求。
     * @throws std::length_error 请求超过批预算。
     * @throws std::out_of_range 自然项索引越界。
     * @throws std::logic_error 几何积分表和绑定侧关联不一致。
     * @throws fem::EvaluationError 侧几何或积分值无效。
     * @throws CudaError 设备分配、传输或执行失败。
     * @see GpuThermalBoundaryTerms
     */
    [[nodiscard]] GpuThermalBoundaryTerms evaluateBoundaryBatch(const PreparedThermalCase& prepared,
                                                                std::span<const std::size_t> naturalTermIndices,
                                                                thermal::GpuBatchLimits limits = {},
                                                                const EvaluatedThermalState* state = nullptr);

    /**
     * @class emberfield::problem::GpuThermalCellTerms
     * @brief 拥有一批体单元的设备端积分结果。
     *
     * @details
     * 第 i 个矩阵和载荷对应 cellRows()[i]，所有分量沿同一母单元局部自由度顺序。稳态的 capacity()
     * 为空，瞬态容量和导热矩阵共用同一批布局。设备数组由各子批对象持有，散入操作借用这些数组时须保持批对象有效。
     *
     * 矩阵批和载荷批的 values() 可供设备累加器直接借用。各批实体的局部自由度下标沿参考元布局解释，活动行通过 cellRows()
     * 映射回 PreparedThermalCase::space()。在只计算局部项的场景也可保留返回对象供后续设备操作使用。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * emberfield::problem::GpuThermalCellTerms sampleCellOnDevice(
     *     const emberfield::problem::PreparedThermalCase& prepared,
     *     std::size_t row,
     *     const emberfield::problem::EvaluatedThermalState* state) {
     *     const std::array rows{row};
     *     return emberfield::problem::evaluateCellBatch(prepared, rows, {}, state);
     * }
     * @endcode
     */
    class GpuThermalCellTerms {
    public:
        /*!
         * @brief 查询批下标对应的活动单元行。
         * @return 由批对象持有的活动行序列。
         */
        [[nodiscard]] const std::vector<std::size_t>& cellRows() const noexcept { return cellRows_; }

        /*!
         * @brief 查询设备导热矩阵批。
         * @return 沿请求行顺序排列的矩阵批引用。
         */
        [[nodiscard]] const thermal::GpuLocalMatrixBatch& conductivity() const noexcept { return conductivity_; }

        /*!
         * @brief 查询设备容量矩阵批。
         * @return 瞬态时为与导热批同序的容量批，稳态为空。
         */
        [[nodiscard]] const std::optional<thermal::GpuLocalMatrixBatch>& capacity() const noexcept { return capacity_; }

        /*!
         * @brief 查询设备体源载荷批。
         * @return 沿请求行顺序排列的向量批引用。
         */
        [[nodiscard]] const thermal::GpuLocalVectorBatch& load() const noexcept { return load_; }

    private:
        friend GpuThermalCellTerms evaluateCellBatch(const PreparedThermalCase& prepared,
                                                     std::span<const std::size_t> cellRows,
                                                     thermal::GpuBatchLimits limits,
                                                     const EvaluatedThermalState* state);

        /*!
         * @brief 接管同批顺序的活动行和设备体积分贡献。
         * @param[in] rows 活动行序列。
         * @param[in] k 同序导热矩阵批。
         * @param[in] m 瞬态的同序容量矩阵批。
         * @param[in] f 同序体源载荷批。
         */
        GpuThermalCellTerms(std::vector<std::size_t> rows, thermal::GpuLocalMatrixBatch k,
                            std::optional<thermal::GpuLocalMatrixBatch> m, thermal::GpuLocalVectorBatch f) :
            cellRows_(std::move(rows)), conductivity_(std::move(k)), capacity_(std::move(m)), load_(std::move(f)) {}

        std::vector<std::size_t> cellRows_; //!< 空间活动行。
        thermal::GpuLocalMatrixBatch conductivity_; //!< 设备K。
        std::optional<thermal::GpuLocalMatrixBatch> capacity_; //!< 设备M。
        thermal::GpuLocalVectorBatch load_; //!< 设备体源合计。
    };

    /**
     * @class emberfield::problem::GpuThermalBoundaryTerms
     * @brief 拥有同类自然项的设备端积分结果及索引。
     *
     * @details
     * 批下标依次映射到
     * naturalTermIndices()。热流结果持有一个设备向量批，对流结果同时持有矩阵批和载荷批。使用结果时先按变体选取贡献，再沿相同批下标读取对应侧。返回的引用随批对象的生命周期有效。
     *
     * 对流项的矩阵批和载荷批共享实体数与迹布局。若同一侧有多个自然定义，原自然项索引可区分它们，散入时同一全局位置累加对应贡献。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * bool isConvectionBatch(const emberfield::problem::PreparedThermalCase& prepared,
     *                        std::size_t naturalIndex,
     *                        const emberfield::problem::EvaluatedThermalState* state) {
     *     const std::array indices{naturalIndex};
     *     const auto batch = emberfield::problem::evaluateBoundaryBatch(prepared, indices, {}, state);
     *     return std::holds_alternative<emberfield::thermal::GpuConvectionBatch>(batch.contribution());
     * }
     * @endcode
     */
    class GpuThermalBoundaryTerms {
    public:
        using Contribution =
            std::variant<thermal::GpuLocalVectorBatch, thermal::GpuConvectionBatch>; //!< 通量或对流设备结果。

        /*!
         * @brief 查询批下标对应的自然项索引。
         * @return 由批对象持有的自然项索引序列。
         */
        [[nodiscard]] const std::vector<std::size_t>& naturalTermIndices() const noexcept {
            return naturalTermIndices_;
        }

        /*!
         * @brief 查询同类边界的设备贡献。
         * @return 热流向量批或配对的对流贡献批。
         */
        [[nodiscard]] const Contribution& contribution() const noexcept { return contribution_; }

    private:
        friend GpuThermalBoundaryTerms evaluateBoundaryBatch(const PreparedThermalCase& prepared,
                                                             std::span<const std::size_t> naturalTermIndices,
                                                             thermal::GpuBatchLimits limits,
                                                             const EvaluatedThermalState* state);

        /*!
         * @brief 接管自然项索引和同序设备贡献。
         * @param[in] rows 自然项索引序列。
         * @param[in] c 热流或对流的设备积分结果。
         */
        GpuThermalBoundaryTerms(std::vector<std::size_t> rows, Contribution c) :
            naturalTermIndices_(std::move(rows)), contribution_(std::move(c)) {}

        std::vector<std::size_t> naturalTermIndices_; //!< 配置自然关联行。
        Contribution contribution_; //!< 设备结果。
    };
} // namespace emberfield::problem
