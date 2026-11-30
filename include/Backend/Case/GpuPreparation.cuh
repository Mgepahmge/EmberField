/**
 * @file include/Backend/Case/GpuPreparation.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 产生可直接交给 GPU 组装的热单元和自然侧贡献。
 *
 * @details 入口按活动单元行或自然项行准备积分表、采样材料和载荷，并借助 Thermal 的 GPU
 * 批次操作形成局部矩阵和向量。批结果携带原行顺序， 调用方据此选择符号映射切片。
 *
 * 瞬态容量与时变参数快照均在各自适用的分支使用。结果持有设备数组，调用方须在所属设备上完成后续组装。
 */
#pragma once
#include <Backend/Case/Preparation.cuh>
#include <Backend/Thermal/GpuElementOperations.cuh>
namespace emberfield::problem {
    class EvaluatedThermalState;
    class GpuThermalCellTerms;
    class GpuThermalBoundaryTerms;
    /*!
     * @brief 计算一批活动单元的设备局部物理项。
     *
     * @details
     * 根据请求行准备等形体积分并上传相同的批几何，分别采样导热与适用的容量。体源按每个单元的关联顺序逐项积分和相加。
     *
     * 设备结果保留请求行顺序，调用方可直接使用同源的映射切片。几何或计算失败时不发布该批，错误可定位到产生问题的实体。
     * @param[in] prepared 联合上下文。
     * @param[in] cellRows 非空活动行数组。
     * @param[in] limits 批预算。
     * @param[in] state 同源物理快照，空值仅支持常量源。
     * @pre Mesh不可变；调用者决定流式分批，当前设备有效。
     * @return 拥有设备K、可选M和体源合计的批；越界/非法形状/数值/CUDA错误传播。
     *
     * @code{.cpp}
     * auto t = evaluateCellBatch(prepared, rows);
     * @endcode
     */
    [[nodiscard]] GpuThermalCellTerms evaluateCellBatch(const PreparedThermalCase& prepared,
                                                        std::span<const std::size_t> cellRows,
                                                        thermal::GpuBatchLimits limits = {},
                                                        const EvaluatedThermalState* state = nullptr);
    /*!
     * @brief 计算一批同类自然边界项的设备贡献。
     *
     * @details
     * 按请求行取物理侧积分表、载荷类型与参数；按批准备共享设备几何。通量结果为局部设备向量，对流结果同时带矩阵与载荷。
     *
     * 批中的迹顺序必须与条件关联一致，结果保留自然项行号。传入的时变状态与准备对象同源时才可取用其采样值。
     * @param[in] prepared 上下文。
     * @param[in] naturalTermIndices 自然项行。
     * @param[in] limits 批预算。
     * @param[in] state 同源物理快照，空值仅支持常量自然条件。
     * @pre 非空且全部Flux或全部Convection，按原输入行顺序。
     * @return 设备侧贡献；混合类型invalid_argument，数值/CUDA失败传播。
     *
     * @code{.cpp}
     * auto t = evaluateBoundaryBatch(prepared, indices);
     * @endcode
     */
    [[nodiscard]] GpuThermalBoundaryTerms evaluateBoundaryBatch(const PreparedThermalCase& prepared,
                                                                std::span<const std::size_t> naturalTermIndices,
                                                                thermal::GpuBatchLimits limits = {},
                                                                const EvaluatedThermalState* state = nullptr);
    /**
     * @class emberfield::problem::GpuThermalCellTerms
     * @brief 一批体单元的设备物理贡献与活动行顺序，供GPU装配消费。
     * @code{.cpp}
     * auto t = evaluateCellBatch(p, rows);
     * @endcode
     */
    class GpuThermalCellTerms {
    public:
        /*!
         * @brief 结果实体到空间行；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.cellRows();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::size_t>& cellRows() const noexcept { return cellRows_; }
        /*!
         * @brief 设备K；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.conductivity();
         * @endcode
         */
        [[nodiscard]] const thermal::GpuLocalMatrixBatch& conductivity() const noexcept { return conductivity_; }
        /*!
         * @brief 瞬态设备M；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.capacity();
         * @endcode
         */
        [[nodiscard]] const std::optional<thermal::GpuLocalMatrixBatch>& capacity() const noexcept { return capacity_; }
        /*!
         * @brief 设备源合计；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.load();
         * @endcode
         */
        [[nodiscard]] const thermal::GpuLocalVectorBatch& load() const noexcept { return load_; }

    private:
        friend GpuThermalCellTerms evaluateCellBatch(const PreparedThermalCase&, std::span<const std::size_t>,
                                                     thermal::GpuBatchLimits, const EvaluatedThermalState*);
        /*!
         * @brief 接管完整结果。
         * @param[in] rows 行。
         * @param[in] k K。
         * @param[in] m M。
         * @param[in] f 源。
         * @pre 同源同序。
         * @note 无返回值。
         * @code{.cpp}
         * GpuThermalCellTerms t(rows, k, m, f);
         * @endcode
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
     * @brief 一批同类型自然项及其稳定来源索引，不提前合并h/T∞。
     * @code{.cpp}
     * auto t = evaluateBoundaryBatch(p, rows);
     * @endcode
     */
    class GpuThermalBoundaryTerms {
    public:
        using Contribution =
            std::variant<thermal::GpuLocalVectorBatch, thermal::GpuConvectionBatch>; //!< 通量或对流设备结果。
        /*!
         * @brief 结果到自然项行；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.naturalTermIndices();
         * @endcode
         */
        [[nodiscard]] const std::vector<std::size_t>& naturalTermIndices() const noexcept {
            return naturalTermIndices_;
        }
        /*!
         * @brief 设备侧贡献；无参数无额外前提。
         * @return 只读值或借用引用。
         * @code{.cpp}
         * auto value = obj.contribution();
         * @endcode
         */
        [[nodiscard]] const Contribution& contribution() const noexcept { return contribution_; }

    private:
        friend GpuThermalBoundaryTerms evaluateBoundaryBatch(const PreparedThermalCase&, std::span<const std::size_t>,
                                                             thermal::GpuBatchLimits, const EvaluatedThermalState*);
        /*!
         * @brief 接管侧结果。
         * @param[in] rows 行。
         * @param[in] c 贡献。
         * @pre 同序。
         * @note 无返回值。
         * @code{.cpp}
         * GpuThermalBoundaryTerms t(rows, c);
         * @endcode
         */
        GpuThermalBoundaryTerms(std::vector<std::size_t> rows, Contribution c) :
            naturalTermIndices_(std::move(rows)), contribution_(std::move(c)) {}
        std::vector<std::size_t> naturalTermIndices_; //!< 配置自然关联行。
        Contribution contribution_; //!< 设备结果。
    };
} // namespace emberfield::problem
