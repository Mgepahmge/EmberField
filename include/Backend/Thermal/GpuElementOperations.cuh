/**
 * @file include/Backend/Thermal/GpuElementOperations.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供设备求积表的上传、复用和批量局部热积分。
 *
 * @details 几何数据只在上传时复制。后续积分提交本次系数和尺度，输出设备局部矩阵或载荷以供后续计算。
 */
#pragma once
#include <Backend/Thermal/ElementOperations.cuh>
#include <Core/DataStructure/Storage/CudaBuffer.cuh>

namespace emberfield::thermal {
    namespace detail {
        class GpuBatchAccess;
        struct GpuBatchIdentity;
    } // namespace detail
    /**
     * @enum GpuBatchKind
     * @brief 区分体表与迹表，GPU入口严格核对kind。
     */
    enum class GpuBatchKind {
        Cell, //!< 体单元批次。
        Facet //!< 边界面批次。
    };

    /**
     * @struct emberfield::thermal::GpuBatchLimits
     * @brief GPU批处理形状和输入大小预算，调用方控制，不取自JSON。
     */
    struct GpuBatchLimits {
        std::size_t maxElements_{65536}; //!< 一个批次的实体数量上限。
        std::size_t maxScalars_{16777216}; //!< 每个平坦数组的元素上限。
    };
    class GpuElementBatch;
    /*!
     * @brief 上传同形状的体积分表。
     *
     * @details 检查有限元空间对象身份与各表的维数、点数、精度及局部维数。每实体最多 4 个局部自由度和 4
     * 个求积点。按实体顺序展平数据后上传至当前设备。
     *
     * @par 容量与所有权
     * 上传前核算实体数以及权重、基值、梯度和候选局部方阵的扁平长度。
     * maxScalars_ 分别约束这些数组的元素数。成功后可以释放主机表，批对象保留设备缓冲区
     * 及有限元空间、母单元身份。后续积分只需提供本次系数和截面尺度。
     *
     * @param[in] tables 非空、同空间且布局一致的主机表序列。
     * @param[in] limits 正的实体数和逐数组标量预算。
     * @return 独立持有设备数据和来源身份的积分批。
     * @throws std::invalid_argument 表为空、预算为零或布局不受支持或不匹配。
     * @throws std::length_error 实体数或平坦数组长度超限。
     * @throws CudaError 设备分配或传输失败。
     */
    [[nodiscard]] GpuElementBatch uploadCellBatch(std::span<const fem::CellIntegrationData> tables,
                                                  GpuBatchLimits limits = {});
    /*!
     * @brief 上传同形状的边界迹积分表。
     *
     * @details 检查有限元空间对象身份与各表的维数、点数、精度及局部维数。每实体最多 3 个局部自由度和 4
     * 个求积点。按实体顺序展平数据后上传至当前设备。
     *
     * @par 侧批顺序
     * 按表序保存物理权重和迹基值，并记录每行的母单元及局部侧号。
     * 预算检查覆盖候选局部方阵的扁平长度，便于同一批后续生成对流结果。
     * 每次上传建立独立的来源身份，后续同源加法应复用同一次上传产生的批。
     *
     * @param[in] tables 非空、同空间且布局一致的主机表序列。
     * @param[in] limits 正的实体数和逐数组标量预算。
     * @return 独立持有设备数据和来源身份的积分批。
     * @throws std::invalid_argument 表为空、预算为零或布局不受支持或不匹配。
     * @throws std::length_error 实体数或平坦数组长度超限。
     * @throws CudaError 设备分配或传输失败。
     */
    [[nodiscard]] GpuElementBatch uploadFacetBatch(std::span<const fem::FacetIntegrationData> tables,
                                                   GpuBatchLimits limits = {});

    /**
     * @class emberfield::thermal::GpuElementBatch
     * @brief 持有可反复积分的同形状设备求积表。
     *
     * @details 上传工厂按输入表顺序排列实体。设 q 为每实体点数、n 为局部自由度数、
     * d 为母单元维数，则每实体分别占 q 个权重、q*n 个基值以及体批中的 q*n*d 个梯度。
     * 边界批保存迹基值，维数仍取母单元维数。物理权重已含几何测度，二维厚度在积分时传入。
     *
     * @par 来源与复用
     * 同批表须属于同一有限元空间实例，并具有相同的维数、自由度数、点数和求积精度。
     * 上传后设备数据独立于原表。批次及结果共同持有来源身份，定位数值异常时可追溯到批行、
     * 母单元和可选局部侧号。同一批可用于不同系数或不同物理项，计算时须选择批次所属设备。
     * 分别上传同一组表会建立不同的来源身份。
     *
     *
     *
     * @par 使用示例
     * 两组体源按同一批的实体与求积点顺序采样，先在设备相加，再一次性回读。
     * @code{.cpp}
     * #include <Backend/Thermal/GpuElementOperations.cuh>
     *
     * std::vector<double> integrateTwoSources(
     *     std::span<const emberfield::fem::CellIntegrationData> tables,
     *     std::span<const double> firstSource, std::span<const double> secondSource,
     *     std::span<const double> sectionScales) {
     *     using namespace emberfield::thermal;
     *     const auto batch = uploadCellBatch(tables);
     *     const auto first = integrateVolumeSourceBatch(batch, firstSource, sectionScales);
     *     const auto second = integrateVolumeSourceBatch(batch, secondSource, sectionScales);
     *     return addLocalVectorBatches(batch, first, second).copyToHost();
     * }
     * @endcode
     */
    class GpuElementBatch {
    public:
        /*!
         * @brief 实体数；无参数无额外前提。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] std::size_t size() const noexcept { return count_; }

        /*!
         * @brief 每实体DOF数；无参数无额外前提。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] std::size_t dofCount() const noexcept { return dofs_; }

        /*!
         * @brief 每实体积分点数；无参数无额外前提。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] std::size_t pointCount() const noexcept { return points_; }

        /*!
         * @brief 母元维数；无参数无额外前提。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] unsigned dimension() const noexcept { return dimension_; }

        /*!
         * @brief 实际精度；无参数无额外前提。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] unsigned exactDegree() const noexcept { return exactDegree_; }

        /*!
         * @brief 体或侧；无参数无额外前提。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] GpuBatchKind kind() const noexcept { return kind_; }

        /*!
         * @brief 分配所属设备；无参数无额外前提。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] int deviceId() const noexcept { return weights_.deviceId(); }

    private:
        GpuElementBatch() = default; //!< 上传工厂候选。
        friend class detail::GpuBatchAccess;
        std::shared_ptr<const detail::GpuBatchIdentity> identity_; //!< 来源及数值失败上下文。
        std::size_t count_{}; //!< 实体数。
        std::size_t dofs_{}; //!< 每实体局部维数。
        std::size_t points_{}; //!< 每实体积分点数。
        unsigned dimension_{}; //!< 母元维数。
        unsigned exactDegree_{}; //!< 精度。
        GpuBatchKind kind_{}; //!< 体/侧。
        CudaBuffer<double> weights_; //!< 设备实际权重。
        CudaBuffer<double> values_; //!< 设备基值或迹值。
        CudaBuffer<double> gradients_; //!< 体实际梯度，侧为空。
    };

    /**
     * @class emberfield::thermal::GpuLocalMatrixBatch
     * @brief 独立持有一批按实体排列的设备局部矩阵。
     *
     * @details 每个实体连续存储 一个行主序方阵，包含 dofCount() * dofCount() 项。
     * 对象共同拥有来源身份，原积分批离开作用域后仍可读取结果。values() 借用设备缓冲区，
     * copyToHost() 同步回读并返回独立的连续数组。外部使用借用缓冲区时须维持对象寿命。
     */
    class GpuLocalMatrixBatch {
    public:
        /*!
         * @brief 查询局部矩阵批包含的实体数。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] std::size_t size() const noexcept { return count_; }

        /*!
         * @brief 查询每个局部方阵的阶数。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] std::size_t dofCount() const noexcept { return dofs_; }

        /*!
         * @brief 借用按实体排列的设备方阵。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] const CudaBuffer<double>& values() const noexcept { return values_; }

        /*!
         * @brief 同步回读各实体的行主序方阵。
         * @pre 无外部异步写。
         * @return 拥有的主机数组；CUDA错误传播。
         */
        [[nodiscard]] std::vector<double> copyToHost() const;

    private:
        GpuLocalMatrixBatch() = default; //!< 仅数值工厂候选。
        friend class detail::GpuBatchAccess;
        std::shared_ptr<const detail::GpuBatchIdentity> identity_; //!< 不可混加的来源身份。
        std::size_t count_{}; //!< 实体数。
        std::size_t dofs_{}; //!< 局部维数。
        CudaBuffer<double> values_; //!< 设备局部贡献。
    };

    /**
     * @class emberfield::thermal::GpuLocalVectorBatch
     * @brief 独立持有一批按实体排列的设备局部载荷。
     *
     * @details 每个实体连续存储 dofCount() 个局部条目。
     * 对象共同拥有来源身份，原积分批离开作用域后仍可读取结果。values() 借用设备缓冲区，
     * copyToHost() 同步回读并返回独立的连续数组。外部使用借用缓冲区时须维持对象寿命。
     */
    class GpuLocalVectorBatch {
    public:
        /*!
         * @brief 查询局部载荷批包含的实体数。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] std::size_t size() const noexcept { return count_; }

        /*!
         * @brief 查询每个局部载荷的条目数。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] std::size_t dofCount() const noexcept { return dofs_; }

        /*!
         * @brief 实体优先的设备结果；无参数无额外前提。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] const CudaBuffer<double>& values() const noexcept { return values_; }

        /*!
         * @brief 显式同步回读整个批次；无参数。
         * @pre 无外部异步写。
         * @return 拥有的主机数组；CUDA错误传播。
         */
        [[nodiscard]] std::vector<double> copyToHost() const;

    private:
        GpuLocalVectorBatch() = default; //!< 仅数值工厂候选。
        friend class detail::GpuBatchAccess;
        std::shared_ptr<const detail::GpuBatchIdentity> identity_; //!< 不可混加的来源身份。
        std::size_t count_{}; //!< 实体数。
        std::size_t dofs_{}; //!< 局部维数。
        CudaBuffer<double> values_; //!< 设备局部贡献。
    };

    /**
     * @class emberfield::thermal::GpuConvectionBatch
     * @brief 一并持有同批同序的设备对流矩阵和环境载荷。
     *
     * @details matrix() 对应空间矩阵中的换热项，load() 对应由环境温度产生的右端项。
     * 二者以相同批行及迹自由度关联。可以分开借用或回读，借用引用须在本结果存活期间使用。
     *
     *
     * @par 使用示例
     * @code{.cpp}
     * #include <Backend/Thermal/GpuElementOperations.cuh>
     *
     * double firstAmbientLoad(const emberfield::thermal::GpuElementBatch& facets,
     *     std::span<const double> h, std::span<const double> ambient,
     *     std::span<const double> sectionScales) {
     *     const auto terms = emberfield::thermal::integrateConvectionBatch(facets, h, ambient, sectionScales);
     *     const auto hostLoad = terms.load().copyToHost();
     *     return hostLoad.front();
     * }
     * @endcode
     */
    class GpuConvectionBatch {
    public:
        /*!
         * @brief 设备对流矩阵；无参数无额外前提。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] const GpuLocalMatrixBatch& matrix() const noexcept { return matrix_; }

        /*!
         * @brief 设备环境载荷；无参数无额外前提。
         * @return 只读值或借用引用。
         */
        [[nodiscard]] const GpuLocalVectorBatch& load() const noexcept { return load_; }

    private:
        friend class detail::GpuBatchAccess;

        /*!
         * @brief 将同一批边界积分的对流矩阵和载荷组合为一个拥有设备数据的结果。
         * @param[in] m 待移入的局部矩阵批。
         * @param[in] f 待移入的局部向量批。
         * @pre 两批结果来自同一次边界积分，批次布局相互匹配。
         * @note 无返回值。
         */
        GpuConvectionBatch(GpuLocalMatrixBatch m, GpuLocalVectorBatch f) : matrix_(std::move(m)), load_(std::move(f)) {}

        GpuLocalMatrixBatch matrix_; //!< 设备H。
        GpuLocalVectorBatch load_; //!< 设备f∞。
    };

    /*!
     * @brief 计算 GPU 批量导热刚度。
     *
     * @details 用物理梯度和逐点导热率生成各单元刚度矩阵，单位 W/K。 校验主机样本后分配输出，Core
     * 上传本次系数并计算，Backend 检查批行数值状态。
     *
     * @par 计算到交付
     * 先核对体批与本次样本，随后依据设备上的物理梯度表计算每实体的局部对称方阵。
     * 第 e 个实体的条目 (a, b) 位于 (e*n + a)*n + b，n 为每实体自由度数。
     * 设备返回逐实体状态，Backend 将首个失败位置映射回母单元。成功时矩阵值仍在设备，
     * 可交给后续装配接口或由 copyToHost() 显式回读。
     *
     * @param[in] batch 体积分批，求积精度至少为 1。
     * @param[in] conductivity 实体优先、实体内按点排列的正有限导热率，单位 W/(m·K)。
     * @param[in] sectionScales 每实体一项。二维用正有限厚度，单位 m。三维各项取 1。
     * @pre 当前设备等于批次设备，逐点数组长度均为批大小乘每实体点数。
     * @return 按原批顺序持有设备条目的新结果，保留该批来源身份。
     * @throws std::invalid_argument 批类别、精度、设备或主机样本不符合要求。
     * @throws fem::EvaluationError 某批行数值不可表示，异常附来源实体。
     * @throws CudaError 设备执行、分配或传输失败。
     */
    [[nodiscard]] GpuLocalMatrixBatch integrateConductivityBatch(const GpuElementBatch& batch,
                                                                 std::span<const double> conductivity,
                                                                 std::span<const double> sectionScales);
    /*!
     * @brief 计算 GPU 批量一致容量。
     *
     * @details 对局部基函数乘积加权，生成一致容量矩阵，单位 J/K。 校验主机样本后分配输出，Core
     * 上传本次系数并计算，Backend 检查批行数值状态。
     *
     * @par 计算到交付
     * 用驻留基值生成各实体的方阵。每个求积项以体热容乘缩放后的物理权重，
     * 再乘对应两个基函数值。保留完整行主序方阵，供装配一致容量及随后组合瞬态系统。
     * 任一实体出现不可表示的数值时，整批候选由局部所有者释放。
     *
     * @param[in] batch 体积分批，求积精度至少为 2。
     * @param[in] volumetricCapacity 实体优先、实体内按点排列的正有限体热容，单位 J/(m³·K)。
     * @param[in] sectionScales 每实体一项。二维用正有限厚度，单位 m。三维各项取 1。
     * @pre 当前设备等于批次设备，逐点数组长度均为批大小乘每实体点数。
     * @return 按原批顺序持有设备条目的新结果，保留该批来源身份。
     * @throws std::invalid_argument 批类别、精度、设备或主机样本不符合要求。
     * @throws fem::EvaluationError 某批行数值不可表示，异常附来源实体。
     * @throws CudaError 设备执行、分配或传输失败。
     */
    [[nodiscard]] GpuLocalMatrixBatch integrateCapacityBatch(const GpuElementBatch& batch,
                                                             std::span<const double> volumetricCapacity,
                                                             std::span<const double> sectionScales);
    /*!
     * @brief 计算 GPU 批量体源载荷。
     *
     * @details 生成各单元的体源右端，正源增加载荷，结果单位 W。 校验主机样本后分配输出，Core
     * 上传本次系数并计算，Backend 检查批行数值状态。
     *
     * @par 重复积分与累加
     * 第 e 个实体的源样本位于从 e*q 起的 q 项，输出从 e*n 起连续存放 n 项。
     * 常量源可在该实体对应的所有积分点重复填值。多个来源可分别用同一个批积分，
     * 再通过 addLocalVectorBatches 在设备上顺序累加，各来源和每次加法均保持数值检查。
     *
     * @param[in] batch 体积分批，求积精度至少为 1。
     * @param[in] source 实体优先、实体内按点排列的有限的有符号体热源，单位 W/m³。
     * @param[in] sectionScales 每实体一项。二维用正有限厚度，单位 m。三维各项取 1。
     * @pre 当前设备等于批次设备，逐点数组长度均为批大小乘每实体点数。
     * @return 按原批顺序持有设备条目的新结果，保留该批来源身份。
     * @throws std::invalid_argument 批类别、精度、设备或主机样本不符合要求。
     * @throws fem::EvaluationError 某批行数值不可表示，异常附来源实体。
     * @throws CudaError 设备执行、分配或传输失败。
     */
    [[nodiscard]] GpuLocalVectorBatch integrateVolumeSourceBatch(const GpuElementBatch& batch,
                                                                 std::span<const double> source,
                                                                 std::span<const double> sectionScales);
    /*!
     * @brief 计算 GPU 批量外向热流载荷。
     *
     * @details 对外向热流取负载荷，正外向通量减少右端，结果单位 W。 校验主机样本后分配输出，Core
     * 上传本次系数并计算，Backend 检查批行数值状态。
     *
     * @par 局部侧载荷
     * 每侧结果使用批内的迹自由度顺序，输入为沿外向方向定义的标量热流密度。
     * 设备用已上传的迹基值与物理权重积分并取负，截面尺度只在本次积分乘入。
     * 局部侧编号参与错误定位，返回的局部载荷可按原迹自由度映射散射。
     *
     * @param[in] batch 侧积分批，求积精度至少为 1。
     * @param[in] outwardFlux 实体优先、实体内按点排列的有限的有符号外向热流密度，单位 W/m²。
     * @param[in] sectionScales 每实体一项。二维用正有限厚度，单位 m。三维各项取 1。
     * @pre 当前设备等于批次设备，逐点数组长度均为批大小乘每实体点数。
     * @return 按原批顺序持有设备条目的新结果，保留该批来源身份。
     * @throws std::invalid_argument 批类别、精度、设备或主机样本不符合要求。
     * @throws fem::EvaluationError 某批行数值不可表示，异常附来源实体。
     * @throws CudaError 设备执行、分配或传输失败。
     */
    [[nodiscard]] GpuLocalVectorBatch integrateOutwardFluxBatch(const GpuElementBatch& batch,
                                                                std::span<const double> outwardFlux,
                                                                std::span<const double> sectionScales);
    /*!
     * @brief 计算 GPU 批量对流贡献。
     *
     * @details 同批生成对流矩阵和环境载荷，分别用于更新左端和右端。 校验主机样本后分配输出，Core
     * 上传本次系数并计算，Backend 检查批行数值状态。
     *
     * @par 成对计算和提交
     * 分配一份设备方阵批及一份设备载荷批，按同一顺序上传换热系数、环境温度和尺度。
     * 同一实体生成矩阵 H 以及环境载荷 f，分别加入全局矩阵和右端。
     * Core 回读每个实体的数值状态。通过全部检查后两份设备结果才一并返回，
     * 其布局分别为每实体 n*n 项与 n 项，并共享同一来源身份。
     *
     * @param[in] batch 侧积分批，求积精度至少为 2。
     * @param[in] coefficient 实体优先、实体内按点排列的非负有限换热系数，单位 W/(m²·K)。
     * @param[in] ambientTemperature 同样本顺序的非负有限环境温度，单位 K。
     * @param[in] sectionScales 每实体一项。二维用正有限厚度，单位 m。三维各项取 1。
     * @pre 当前设备等于批次设备，逐点数组长度均为批大小乘每实体点数。
     * @return 按原批顺序持有设备条目的新结果，保留该批来源身份。
     * @throws std::invalid_argument 批类别、精度、设备或主机样本不符合要求。
     * @throws fem::EvaluationError 某批行数值不可表示，异常附来源实体。
     * @throws CudaError 设备执行、分配或传输失败。
     */
    [[nodiscard]] GpuConvectionBatch integrateConvectionBatch(const GpuElementBatch& batch,
                                                              std::span<const double> coefficient,
                                                              std::span<const double> ambientTemperature,
                                                              std::span<const double> sectionScales);
    /*!
     * @brief 在设备上相加两份同源局部载荷。
     *
     * @details 以批次身份、形状和设备核对两输入。逐批行执行加和并检查数值状态，成功时返回自有设备数组。
     *
     * @par 同源条件
     * 两个结果须共享 batch 的上传身份。实体数及局部自由度数相同只是形状条件，
     * 身份还约束实体和局部槽对应关系。成功结果可以继续作为同批后续累加的输入。
     * 计算期间输入批保持只读，数值检查失败时整份新候选被释放。
     *
     * @param[in] batch 两份结果共享的来源批。
     * @param[in] left 左操作数。
     * @param[in] right 右操作数。
     * @pre 当前设备与批设备一致。
     * @return 同源且同序的新局部向量批。
     * @throws std::invalid_argument 来源身份、形状或设备不匹配。
     * @throws fem::EvaluationError 批行加和不可表示。
     * @throws CudaError 设备操作失败。
     */
    [[nodiscard]] GpuLocalVectorBatch addLocalVectorBatches(const GpuElementBatch& batch,
                                                            const GpuLocalVectorBatch& left,
                                                            const GpuLocalVectorBatch& right);
} // namespace emberfield::thermal
