/**
 * @file include/Core/DataStructure/Thermal/MaterialElement.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义变物性单元积分的设备批次和逐单元诊断。
 *
 * @details 输入视图将物性样本与同序的几何求积表关联，输出视图借用局部矩阵、
 * 蓄热向量与状态数组。调用方可以在几何不变时复用几何表和输出空间，每轮更新物性样本。
 * 主机单元入口与 CUDA 批量入口使用同一种单元状态，调用方根据状态决定是否消费对应输出。
 */
#pragma once
#include <Core/DataStructure/Thermal/MaterialSampling.cuh>

namespace emberfield::thermal {
    /**
     * @struct MaterialElementBatchView
     * @brief 借用同类 P1 单元的设备求积表和物性样本。
     *
     * @details 同批单元具有相同的空间维数、局部自由度数、求积点数和规则精度阶。
     * 支持二维 P1 三角形和三维 P1 四面体。稳态需要至少一次精确规则，
     * 瞬态的一致容量积分需要至少二次精确规则。
     *
     * @par 布局与单位
     * 批内单元 e 的局部求积点 q 对应 p = e*points_+q。weights_[p] 和 samples_[p]
     * 必须对应同一空间点。该点的第 a 个基函数值在 values_[p*dofs_+a]，
     * 第 j 个物理梯度分量在 gradients_[(p*dofs_+a)*dimension_+j]，单位为 1/m。
     * 权重已包含几何映射的面积或体积，scales_[e] 在二维取以 m 表示的正有限厚度，
     * 在三维取 1。二维厚度由积分乘积施加一次。
     *
     * @par 借用与复用
     * 复制视图只复制指针和形状。调用方保证数组长度、索引顺序和几何表内容，
     * 并保证所有存储在执行设备上可读，直到同步积分返回。稳态只读取导热所需的数据，
     * 可省略 values_。稳态和瞬态都要求有效的导热率样本。瞬态还要求存在可用的焓差记录。
     */
    struct MaterialElementBatchView {
        std::size_t count_; //!< 批内单元数。
        unsigned dofs_; //!< 三角形为 3，四面体为 4。
        unsigned points_; //!< 每单元积分点数。
        unsigned dimension_; //!< 物理维数，取 2 或 3。
        unsigned degree_; //!< 积分规则精度阶，瞬态至少为 2。
        const double* weights_; //!< 长度为 count_*points_ 的物理权重。
        const double* values_; //!< 长度为 count_*points_*dofs_ 的基值。稳态可为空。
        const double* gradients_; //!< 长度为 count_*points_*dofs_*dimension_ 的物理梯度。
        const double* scales_; //!< 每个单元一个截面尺度。
        const MaterialPointSample* samples_; //!< 与权重同序的设备材料样本。
    };

    /**
     * @enum MaterialElementCode
     * @brief 表示一个单元的积分是否成功。
     *
     * @details 这些状态描述已经进入积分流程的单元。批次形状、主机输出长度及 CUDA
     * 调用错误由相应接口抛出异常。调用方依据状态读取本次单元输出，或定位失败的输入。
     */
    enum class MaterialElementCode {
        ok, //!< 所请求的全部局部贡献可使用。
        invalidScale, //!< 厚度非法或三维尺度不为 1。
        invalidSample, //!< 材料取样失败，或样本数值不满足本次积分契约。
        numericalOverflow, //!< 至少一个局部乘加非有限。
        numericalUnderflow //!< 要求非零的矩阵贡献全部消失。
    };

    /**
     * @struct MaterialElementStatus
     * @brief 保存一个单元的结果状态及失败点。
     *
     * @details invalidSample 时 point_ 指向该单元第一个失败的局部求积点。
     * 在设备批次中，使用 e*points_+point_ 定位原始样本。若样本记录了失败字段，
     * 可继续读取其公式求值或焓差诊断。若材料取样成功但传入的数值违反积分契约，
     * 应检查该点的导热率、有效热容及焓差。其余状态只定位到单元。
     * 瞬态成功时 enthalpyError_ 按截面尺度和求积权重绝对值汇总逐点误差，
     * 单位 J。使用权重绝对值可避免误差估计的正负抵消。
     */
    struct MaterialElementStatus {
        MaterialElementCode code_; //!< 单元状态。
        unsigned point_; //!< 局部求积点号，仅在 invalidSample 时有效。
        double enthalpyError_; //!< 本单元加权焓差绝对误差估计，单位 J，稳态或失败时为零。
    };

    /**
     * @struct MaterialElementSummary
     * @brief 汇总批次的首个失败单元及焓差误差估计。
     *
     * @details 合并时保留下标最小的失败单元。误差字段只累计成功单元，
     * 批次存在失败时不能把这一部分累计作为完整物理步的误差量。
     * 成功批次可将该值与其他批的误差相加，瞬态再除以实际步长。
     */
    struct MaterialElementSummary {
        std::size_t failedCell_; //!< 批内失败单元下标，无失败时为 std::size_t 的最大值。
        MaterialElementStatus failure_; //!< 首个失败单元的状态。
        double enthalpyError_; //!< 成功单元的加权误差估计总和，单位 J。
    };

    /**
     * @struct MaterialElementBatchOutput
     * @brief 借用连续布局的设备输出数组。
     *
     * @details 设 n 为局部自由度数，批内单元 e 的矩阵条目 (a,b) 写入
     * (e*n+a)*n+b，向量条目 a 写入 e*n+a。矩阵按局部顺序镜像上三角，
     * 两个三角区均在成功时完整写出。status_[e] 与同下标单元对应。
     *
     * @par 求解模式与单位
     * capacity_ 和 storage_ 同时为空表示稳态，同时有效表示瞬态。
     * 瞬态的 storage_ 保存有向能量变化，升温为正，降温为负。
     * 后续热功率残差使用该向量除以实际时间步长。capacity_ 保存与候选迭代匹配的一致容量矩阵。
     *
     * @par 可用性与复用
     * 数值或材料失败的单元保留上次写入的矩阵和向量，仅覆盖状态。
     * 因此即使缓冲保留有限数值，也须逐单元检查本次状态后再消费。CUDA 执行异常时
     * 批次可能只完成部分写入。调用方负责输出的存储、使用次序和后续散布。
     */
    struct MaterialElementBatchOutput {
        double* conductivity_; //!< 导热矩阵，单位 W/K。
        double* capacity_; //!< 一致容量矩阵，单位 J/K。
        double* storage_; //!< 积分后的有向焓差向量，单位 J。
        MaterialElementStatus* status_; //!< 每单元一个状态，非空批要求有效。
    };
} // namespace emberfield::thermal
