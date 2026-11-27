/**
 * @file include/Core/Algorithms/Thermal/ElementIntegration.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 在调用方提供的局部数组上执行热传导积分。
 *
 * @details 按计算步骤组织操作，并显式接收输入与可写工作区。
 */
#pragma once
#include <Core/DataStructure/Thermal/IntegrationView.cuh>
namespace emberfield::algorithms::thermal {
    /*!
     * @brief 计算局部贡献，保留原有扩展精度乘加及上下三角对称顺序。
     * @param[in] t 有效只读物理积分视图。
     * @param[in] s 正厚度或三维1。
     * @pre 输入系数样本长度等于积分点数、数值范围有效；输出不交叠输入。
     * @note 无，原地写输出；错误可能留下部分候选，不分配存储。
     * @throws std::invalid_argument 样本、精度、厚度或输出形状非法。
     * @throws fem::EvaluationError 浮点上溢、整体消失等不可表示数值。
     * @code
     * integrateConductivity(view,coefficients,1,out);
     * @endcode
     * @param[in] k 逐积分点的正热导率。
     * @param[out] out 调用者分配的完整局部矩阵或向量输出。
     */
    void integrateConductivity(emberfield::thermal::IntegrationView t, std::span<const double> k, double s,
                               std::span<double> out);
    /*!
     * @brief 计算局部贡献，保留原有扩展精度乘加及上下三角对称顺序。
     * @param[in] t 有效只读物理积分视图。
     * @param[in] s 正厚度或三维1。
     * @pre 输入系数样本长度等于积分点数、数值范围有效；输出不交叠输入。
     * @note 无，原地写输出；错误可能留下部分候选，不分配存储。
     * @throws std::invalid_argument 样本、精度、厚度或输出形状非法。
     * @throws fem::EvaluationError 浮点上溢、整体消失等不可表示数值。
     * @code
     * integrateCapacity(view,coefficients,1,out);
     * @endcode
     * @param[in] c 逐积分点的正体积热容，或GEMM可写行主序结果。
     * @param[out] out 调用者分配的完整局部矩阵或向量输出。
     */
    void integrateCapacity(emberfield::thermal::IntegrationView t, std::span<const double> c, double s,
                           std::span<double> out);
    /*!
     * @brief 计算局部贡献，保留原有扩展精度乘加及上下三角对称顺序。
     * @param[in] t 有效只读物理积分视图。
     * @param[in] s 正厚度或三维1。
     * @pre 输入系数样本长度等于积分点数、数值范围有效；输出不交叠输入。
     * @note 无，原地写输出；错误可能留下部分候选，不分配存储。
     * @throws std::invalid_argument 样本、精度、厚度或输出形状非法。
     * @throws fem::EvaluationError 浮点上溢、整体消失等不可表示数值。
     * @code
     * integrateVolumeSource(view,coefficients,1,out);
     * @endcode
     * @param[out] out 调用者分配的完整局部矩阵或向量输出。
     * @param[in] source 逐积分点的有符号体源。
     */
    void integrateVolumeSource(emberfield::thermal::IntegrationView t, std::span<const double> source, double s,
                               std::span<double> out);
    /*!
     * @brief 计算局部贡献，保留原有扩展精度乘加及上下三角对称顺序。
     * @param[in] t 有效只读物理积分视图。
     * @param[in] s 正厚度或三维1。
     * @pre 输入系数样本长度等于积分点数、数值范围有效；输出不交叠输入。
     * @note 无，原地写输出；错误可能留下部分候选，不分配存储。
     * @throws std::invalid_argument 样本、精度、厚度或输出形状非法。
     * @throws fem::EvaluationError 浮点上溢、整体消失等不可表示数值。
     * @code
     * integrateOutwardFlux(view,coefficients,1,out);
     * @endcode
     * @param[in] flux 逐积分点的有符号向外通量。
     * @param[out] out 调用者分配的完整局部矩阵或向量输出。
     */
    void integrateOutwardFlux(emberfield::thermal::IntegrationView t, std::span<const double> flux, double s,
                              std::span<double> out);
    /*!
     * @brief 计算局部贡献，保留原有扩展精度乘加及上下三角对称顺序。
     * @param[in] t 有效只读物理积分视图。
     * @param[in] s 正厚度或三维1。
     * @pre 输入系数样本长度等于积分点数、数值范围有效；输出不交叠输入。
     * @note 无，原地写输出；错误可能留下部分候选，不分配存储。
     * @throws std::invalid_argument 样本、精度、厚度或输出形状非法。
     * @throws fem::EvaluationError 浮点上溢、整体消失等不可表示数值。
     * @code
     * integrateConvection(view,h,ambient,1,matrix,load);
     * @endcode
     * @param[in] ambient 逐积分点的非负环境绝对温度。
     * @param[in] h 逐积分点的非负换热系数。
     * @param[in] load 调用者分配的对流局部载荷输出。
     * @param[in] matrix 借用行主序矩阵；对流接口为可写局部矩阵输出。
     */
    void integrateConvection(emberfield::thermal::IntegrationView t, std::span<const double> h,
                             std::span<const double> ambient, double s, std::span<double> matrix,
                             std::span<double> load);
} // namespace emberfield::algorithms::thermal
