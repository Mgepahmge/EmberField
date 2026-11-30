/**
 * @file include/Backend/Thermal/GpuElementOperations.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供持有设备积分表的批量热单元计算入口。
 *
 * @details 体批与侧批携带积分数据、来源及设备，计算批读入按实体和求积点排列的系数，输出设备局部矩阵或载荷。Core
 * 调度运算和回收状态，Backend 将失败定位到所属母元与侧。
 *
 * 多个数值批可复用同一份几何上传结果。同源条件和局部维度决定哪些载荷批可原位或重新组合。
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
     * @brief 上传同形状体积分表。
     *
     * @details
     * 将形状相容的单元积分表展平，以实体、积分点和局部基函数为索引上传物理权重、基函数值和物理梯度。结果保存每个批行的源单元身份，供后续在设备状态发生错误时定位。
     *
     * 批次绑定创建时的 CUDA 设备。导热、容量和体热源操作可以反复借用同一批次，只为新的系数样本和局部结果准备临时数据。
     *
     * @throws std::invalid_argument 表维度或积分布局不一致。
     *
     * @param[in] tables 同维、同n/q和同space的表。
     * @param[in] limits 正预算。
     * @pre 输入非空，空间不变。
     * @return 拥有设备几何的批；非法形状invalid_argument，超额length_error，CUDA失败CudaError。
     * @code{.cpp}
     * auto b = uploadCellBatch(tables);
     * @endcode
     */
    [[nodiscard]] GpuElementBatch uploadCellBatch(std::span<const fem::CellIntegrationData> tables,
                                                  GpuBatchLimits limits = {});
    /*!
     * @brief 上传同形状侧积分表。
     *
     * @details
     * 将形状相容的侧迹积分表和物理权重展平并上传，记录每个批行的母单元和局部侧。侧积分复用这些表，只上传本次热流或对流样本。
     *
     * 后续结果的行号与输入侧表顺序相同。调用者可用原来的有序迹自由度映射将每个批行散布到全局系统。
     *
     * @throws std::invalid_argument 表维度或积分布局不一致。
     *
     * @param[in] tables 同维、同nf/q及同space的表。
     * @param[in] limits 正预算。
     * @pre 非空。
     * @return 设备迹批，失败同体批。
     * @code{.cpp}
     * auto b = uploadFacetBatch(tables);
     * @endcode
     */
    [[nodiscard]] GpuElementBatch uploadFacetBatch(std::span<const fem::FacetIntegrationData> tables,
                                                   GpuBatchLimits limits = {});
    /**
     * @class emberfield::thermal::GpuElementBatch
     * @brief 拥有一批可复用的设备热积分数据。
     *
     * @details
     * 同一批次具有相同活动维数、每实体自由度数与积分点数。体批保存导热所需梯度，侧批保存迹数据；权重和基值沿实体、求积点、局部编号依次解释。
     *
     * 持有源身份与所属设备，用于在操作时核对结果归属并定位错误。每次积分可以上传新系数，结果与几何批次可独立持有；共享身份仍约束可以组合的结果。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * auto batch = uploadCellBatch(tables);
     * auto k = integrateConductivityBatch(batch, conductivity, sectionScales);
     * @endcode
     */
    class GpuElementBatch {
    public:
        /*!
         * @brief 实体数；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.size();
         * @endcode
         */
        [[nodiscard]] std::size_t size() const noexcept { return count_; }
        /*!
         * @brief 每实体DOF数；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.dofCount();
         * @endcode
         */
        [[nodiscard]] std::size_t dofCount() const noexcept { return dofs_; }
        /*!
         * @brief 每实体积分点数；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.pointCount();
         * @endcode
         */
        [[nodiscard]] std::size_t pointCount() const noexcept { return points_; }
        /*!
         * @brief 母元维数；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.dimension();
         * @endcode
         */
        [[nodiscard]] unsigned dimension() const noexcept { return dimension_; }
        /*!
         * @brief 实际精度；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.exactDegree();
         * @endcode
         */
        [[nodiscard]] unsigned exactDegree() const noexcept { return exactDegree_; }
        /*!
         * @brief 体或侧；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.kind();
         * @endcode
         */
        [[nodiscard]] GpuBatchKind kind() const noexcept { return kind_; }
        /*!
         * @brief 分配所属设备；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.deviceId();
         * @endcode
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
     * @brief 方阵批的设备所有权，结果不自动回读主机。
     * @code{.cpp}
     * auto v = integrateConductivityBatch(batch, samples, scales);
     * @endcode
     */
    class GpuLocalMatrixBatch {
    public:
        /*!
         * @brief 实体数；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.size();
         * @endcode
         */
        [[nodiscard]] std::size_t size() const noexcept { return count_; }
        /*!
         * @brief 每实体DOF数；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.dofCount();
         * @endcode
         */
        [[nodiscard]] std::size_t dofCount() const noexcept { return dofs_; }
        /*!
         * @brief 实体优先的设备结果；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.values();
         * @endcode
         */
        [[nodiscard]] const CudaBuffer<double>& values() const noexcept { return values_; }
        /*!
         * @brief 显式同步回读整个批次；无参数。
         * @pre 无外部异步写。
         * @return 拥有的主机数组；CUDA错误传播。
         * @code{.cpp}
         * auto host = result.copyToHost();
         * @endcode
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
     * @brief 向量批的设备所有权，结果不自动回读主机。
     * @code{.cpp}
     * auto v = integrateVolumeSourceBatch(batch, samples, scales);
     * @endcode
     */
    class GpuLocalVectorBatch {
    public:
        /*!
         * @brief 实体数；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.size();
         * @endcode
         */
        [[nodiscard]] std::size_t size() const noexcept { return count_; }
        /*!
         * @brief 每实体DOF数；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.dofCount();
         * @endcode
         */
        [[nodiscard]] std::size_t dofCount() const noexcept { return dofs_; }
        /*!
         * @brief 实体优先的设备结果；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.values();
         * @endcode
         */
        [[nodiscard]] const CudaBuffer<double>& values() const noexcept { return values_; }
        /*!
         * @brief 显式同步回读整个批次；无参数。
         * @pre 无外部异步写。
         * @return 拥有的主机数组；CUDA错误传播。
         * @code{.cpp}
         * auto host = result.copyToHost();
         * @endcode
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
     * @brief 一批同序对流矩阵与载荷的组合。
     * @code{.cpp}
     * auto c = integrateConvectionBatch(batch, h, ambient, scales);
     * @endcode
     */
    class GpuConvectionBatch {
    public:
        /*!
         * @brief 设备对流矩阵；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.matrix();
         * @endcode
         */
        [[nodiscard]] const GpuLocalMatrixBatch& matrix() const noexcept { return matrix_; }
        /*!
         * @brief 设备环境载荷；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.load();
         * @endcode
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
     * @brief 批量GPU积分导热。
     *
     * @details
     * 为每个单元分别积分各向同性导热矩阵。算子用共享权重表和物理基函数梯度乘积为每个局部条目求和，设备结果按批行连续存放，每个局部方阵采用行主序。
     *
     * 每个单元必须提供一整行积分点样本，常系数也按积分点数重复填充。算子同步检查逐实体错误码，成功时矩阵仍留在创建批次的设备，能够直接送入组装。
     *
     * @throws fem::EvaluationError 某个单元的积分结果不可表示。
     *
     * @param[in] batch 设备几何批。
     * @param[in] conductivity 按e*q+r排列的有限系数，取值范围与单表接口一致。
     * @param[in] sectionScales 每实体二维厚度或三维1。
     * @pre 系数来源按同表点顺序，数量为size*pointCount，当前设备必须为批次设备。
     * @return 全部有限的设备局部结果；错误参数invalid_argument、数值失败EvaluationError、CUDA失败CudaError。
     * @note 同步错误检查只回读每实体状态，不回读全部矩阵；无逐单元kernel启动。
     * @code{.cpp}
     * // 单元表来自同一空间，并使用适用于该积分的求积规则。
     * const auto batch = uploadCellBatch(cellTables);
     * const std::vector<double> conductivity(batch.size() * batch.pointCount(), 45.0);
     * // 三维模型的截面因子为 1。二维模型在此传入各实体的厚度。
     * const std::vector<double> scales(batch.size(), 1.0);
     *
     * const auto matrix = integrateConductivityBatch(batch, conductivity, scales);
     * // matrix 仍在设备上，可直接按原始批行顺序组装。
     * @endcode
     */
    [[nodiscard]] GpuLocalMatrixBatch integrateConductivityBatch(const GpuElementBatch& batch,
                                                                 std::span<const double> conductivity,
                                                                 std::span<const double> sectionScales);
    /*!
     * @brief 批量GPU积分一致容量。
     *
     * @details
     * 按批计算一致热容量矩阵。使用基函数值的乘积和二次精确规则对体积热容积分，各批行的矩阵沿用该单元的局部自由度次序。
     *
     * 热容数组须按单元及积分点展平，与设备批中的权重次序一致。结果在设备上保留，主机只接收用于检查积分是否可表示的状态。
     *
     * @throws fem::EvaluationError 某个单元的积分结果不可表示。
     *
     * @param[in] batch 设备几何批。
     * @param[in] volumetricCapacity 按e*q+r排列的有限系数，取值范围与单表接口一致。
     * @param[in] sectionScales 每实体二维厚度或三维1。
     * @pre 系数来源按同表点顺序，数量为size*pointCount，当前设备必须为批次设备。
     * @return 全部有限的设备局部结果；错误参数invalid_argument、数值失败EvaluationError、CUDA失败CudaError。
     * @note 同步错误检查只回读每实体状态，不回读全部矩阵；无逐单元kernel启动。
     * @code{.cpp}
     * // 单元表来自同一空间，并使用适用于该积分的求积规则。
     * const auto batch = uploadCellBatch(cellTables);
     * const std::vector<double> capacity(batch.size() * batch.pointCount(), 2.5e6);
     * // 三维模型的截面因子为 1。二维模型在此传入各实体的厚度。
     * const std::vector<double> scales(batch.size(), 1.0);
     *
     * const auto matrix = integrateCapacityBatch(batch, capacity, scales);
     * // matrix 仍在设备上，可直接按原始批行顺序组装。
     * @endcode
     */
    [[nodiscard]] GpuLocalMatrixBatch integrateCapacityBatch(const GpuElementBatch& batch,
                                                             std::span<const double> volumetricCapacity,
                                                             std::span<const double> sectionScales);
    /*!
     * @brief 批量GPU积分体源。
     *
     * @details
     * 以单元为批行，将体源样本与基函数值、物理积分权重及尺度相乘并累加。样本按单元和积分点展平，截面尺度按单元提供。
     *
     * 载荷向量保留与批次一致的设备和身份，可与同一批次的其他体源贡献相加。状态检查通过后才返回载荷。
     *
     * @throws fem::EvaluationError 某个单元的积分结果不可表示。
     *
     * @param[in] batch 设备几何批。
     * @param[in] source 按e*q+r排列的有限系数，取值范围与单表接口一致。
     * @param[in] sectionScales 每实体二维厚度或三维1。
     * @pre 系数来源按同表点顺序，数量为size*pointCount，当前设备必须为批次设备。
     * @return 全部有限的设备局部结果；错误参数invalid_argument、数值失败EvaluationError、CUDA失败CudaError。
     * @note 同步错误检查只回读每实体状态，不回读全部矩阵；无逐单元kernel启动。
     * @code{.cpp}
     * // 单元表来自同一空间，并使用适用于该积分的求积规则。
     * const auto batch = uploadCellBatch(cellTables);
     * const std::vector<double> source(batch.size() * batch.pointCount(), 1200.0);
     * // 三维模型的截面因子为 1。二维模型在此传入各实体的厚度。
     * const std::vector<double> scales(batch.size(), 1.0);
     *
     * const auto load = integrateVolumeSourceBatch(batch, source, scales);
     * // load 仍在设备上，可直接按原始批行顺序组装。
     * @endcode
     */
    [[nodiscard]] GpuLocalVectorBatch integrateVolumeSourceBatch(const GpuElementBatch& batch,
                                                                 std::span<const double> source,
                                                                 std::span<const double> sectionScales);
    /*!
     * @brief 批量GPU积分向外通量负载荷。
     *
     * @details
     * 使用侧迹积分表逐侧计算右端热流载荷，按向外通量为正的约定，对正输入产生负贡献。输入的逐点样本以每侧的积分点连续排列。
     *
     * 成功返回的设备向量按侧迹自由度顺序保存，并沿用输入批次的行身份。组装按照相同的侧迹映射将条目加到全局载荷。
     *
     * @throws fem::EvaluationError 某条侧的积分结果不可表示。
     *
     * @param[in] batch 设备几何批。
     * @param[in] outwardFlux 按e*q+r排列的有限系数，取值范围与单表接口一致。
     * @param[in] sectionScales 每实体二维厚度或三维1。
     * @pre 系数来源按同表点顺序，数量为size*pointCount，当前设备必须为批次设备。
     * @return 全部有限的设备局部结果；错误参数invalid_argument、数值失败EvaluationError、CUDA失败CudaError。
     * @note 同步错误检查只回读每实体状态，不回读全部矩阵；无逐单元kernel启动。
     * @code{.cpp}
     * // 侧表来自同一空间，并使用适用于该积分的求积规则。
     * const auto batch = uploadFacetBatch(facetTables);
     * const std::vector<double> outwardFlux(batch.size() * batch.pointCount(), 80.0);
     * // 三维模型的截面因子为 1。二维模型在此传入各实体的厚度。
     * const std::vector<double> scales(batch.size(), 1.0);
     *
     * const auto load = integrateOutwardFluxBatch(batch, outwardFlux, scales);
     * // load 仍在设备上，可直接按原始批行顺序组装。
     * @endcode
     */
    [[nodiscard]] GpuLocalVectorBatch integrateOutwardFluxBatch(const GpuElementBatch& batch,
                                                                std::span<const double> outwardFlux,
                                                                std::span<const double> sectionScales);
    /*!
     * @brief 批量GPU积分对流矩阵和载荷。
     *
     * @details
     * 对每条侧计算对流系数加权的迹基函数乘积及对流系数乘环境温度的载荷项。系数和环境温度分别按侧和积分点展平，二者使用同一尺度和侧的物理测度。
     *
     * 一次积分产生设备矩阵和设备载荷，两个结果使用相同批行身份。遇到不可表示的条目时按错误批行报告所在母单元和局部侧。
     *
     * @throws fem::EvaluationError 某条侧的矩阵或载荷不可表示。
     *
     * @param[in] batch 设备几何批。
     * @param[in] coefficient 按e*q+r排列的有限系数，取值范围与单表接口一致。
     * @param[in] ambientTemperature 按点非负K值。
     * @param[in] sectionScales 每实体二维厚度或三维1。
     * @pre 系数来源按同表点顺序，数量为size*pointCount，当前设备必须为批次设备。
     * @return 全部有限的设备局部结果；错误参数invalid_argument、数值失败EvaluationError、CUDA失败CudaError。
     * @note 同步错误检查只回读每实体状态，不回读全部矩阵；无逐单元kernel启动。
     * @code{.cpp}
     * // 侧表来自同一空间，并使用适用于该积分的求积规则。
     * const auto batch = uploadFacetBatch(facetTables);
     * const std::vector<double> coefficient(batch.size() * batch.pointCount(), 12.0);
     * const std::vector<double> ambient(batch.size() * batch.pointCount(), 293.15);
     * // 三维模型的截面因子为 1。二维模型在此传入各实体的厚度。
     * const std::vector<double> scales(batch.size(), 1.0);
     *
     * const auto convection = integrateConvectionBatch(batch, coefficient, ambient, scales);
     * const auto& localMatrix = convection.matrix();
     * const auto& localLoad = convection.load();
     * @endcode
     */
    [[nodiscard]] GpuConvectionBatch integrateConvectionBatch(const GpuElementBatch& batch,
                                                              std::span<const double> coefficient,
                                                              std::span<const double> ambientTemperature,
                                                              std::span<const double> sectionScales);
    /*!
     * @brief 在GPU上对同源局部向量逐项相加。
     *
     * @details
     * 逐项相加两个设备批的局部载荷，结果保持每批行的形状与顺序。该操作可用于把同一批单元的独立体源贡献合成为一次组装的设备输入。
     *
     * 批次身份以及源向量的元数据均参与检查。结果拥有独立设备内存，返回之前检查逐实体加和是否可表示。
     *
     * @throws std::invalid_argument 来源身份或设备不相容。
     * @throws fem::EvaluationError 加和得到不可表示的局部条目。
     *
     * @param[in] batch 几何来源。
     * @param[in] left 左贡献。
     * @param[in] right 右贡献。
     * @pre 同一批来源、设备和形状。
     * @return 新设备向量，不改输入；非有限和抛EvaluationError。
     * @code{.cpp}
     * auto sum = addLocalVectorBatches(batch, a, b);
     * @endcode
     */
    [[nodiscard]] GpuLocalVectorBatch addLocalVectorBatches(const GpuElementBatch& batch,
                                                            const GpuLocalVectorBatch& left,
                                                            const GpuLocalVectorBatch& right);
} // namespace emberfield::thermal
