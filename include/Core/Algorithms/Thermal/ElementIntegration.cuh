/**
 * @file include/Core/Algorithms/Thermal/ElementIntegration.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 计算单元导热、容量、源及自然边界局部贡献。
 *
 * @details
 * 积分按借用表的点、权重、基值或梯度累积，体项和侧项统一使用截面因子。对流输出同时写入局部矩阵与环境温度载荷，数值越界给出所属母元或侧。
 */
#pragma once
#include <Core/DataStructure/Thermal/IntegrationView.cuh>
#include <string>
namespace emberfield::algorithms::thermal {
    /*!
     * @brief 计算局部贡献，保留原有扩展精度乘加及上下三角对称顺序。
     *
     * @details
     * 逐点取正导热系数、物理权重和截面因子，计算每对物理基函数梯度的内积。为每一对局部自由度累加导热刚度，最后把已计算的三角部分复制到另一侧，使矩阵严格对称。
     *
     * 权重按点索引，梯度按积分点、基函数和空间分量展平。调用方提供 n×n
     * 个按行主序排列的输出槽。积分过程检查乘加结果可表示，异常含母单元身份。
     *
     * @param[out] out 容量为局部自由度数平方的行主序刚度矩阵。
     *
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
     */
    void integrateConductivity(emberfield::thermal::IntegrationView t, std::span<const double> k, double s,
                               std::span<double> out);
    /*!
     * @brief 计算局部贡献，保留原有扩展精度乘加及上下三角对称顺序。
     *
     * @details
     * 使用二次精确积分规则。对每个积分点，把正体积热容、物理权重和截面因子与两个基函数值的乘积相乘，累加一致热容量矩阵。
     *
     * 输出以局部自由度编号为行列，三角复制得到对称矩阵。传入一阶精确的规则会被拒绝；调用者需从同一单元取得相容的积分表和局部映射。
     *
     * @param[in] c 与积分点一一对应的严格正体积热容。
     * @param[out] out 容量为局部自由度数平方的行主序热容量矩阵。
     *
     * @param[in] t 有效只读物理积分视图。
     * @param[in] s 正厚度或三维1。
     * @pre 输入系数样本长度等于积分点数、数值范围有效；输出不交叠输入。
     * @note 无，原地写输出；错误可能留下部分候选，不分配存储。
     * @throws std::invalid_argument 样本、精度、厚度或输出形状非法。
     * @throws fem::EvaluationError 浮点上溢、整体消失等不可表示数值。
     * @code
     * integrateCapacity(view,coefficients,1,out);
     * @endcode
     */
    void integrateCapacity(emberfield::thermal::IntegrationView t, std::span<const double> c, double s,
                           std::span<double> out);
    /*!
     * @brief 计算局部贡献，保留原有扩展精度乘加及上下三角对称顺序。
     *
     * @details
     * 按物理权重积分有符号体积热源与各基函数值的乘积，乘入截面因子，将每点贡献加到同一局部自由度。至少需要一次精确的规则。
     *
     * 输出向量一项对应一个母元基函数。常源项也按点填充样本，多个源可在保持相同局部顺序的前提下先分别积分再累加。
     *
     * @param[out] out 长度为单元局部自由度数的载荷向量。
     *
     * @param[in] t 有效只读物理积分视图。
     * @param[in] s 正厚度或三维1。
     * @pre 输入系数样本长度等于积分点数、数值范围有效；输出不交叠输入。
     * @note 无，原地写输出；错误可能留下部分候选，不分配存储。
     * @throws std::invalid_argument 样本、精度、厚度或输出形状非法。
     * @throws fem::EvaluationError 浮点上溢、整体消失等不可表示数值。
     * @code
     * integrateVolumeSource(view,coefficients,1,out);
     * @endcode
     * @param[in] source 逐积分点的有符号体源。
     */
    void integrateVolumeSource(emberfield::thermal::IntegrationView t, std::span<const double> source, double s,
                               std::span<double> out);
    /*!
     * @brief 计算局部贡献，保留原有扩展精度乘加及上下三角对称顺序。
     *
     * @details
     * 对边界迹基函数积分指定的热流样本。代码以向外为正，因而将每个正向外通量的贡献以负号加入局部右端。物理权重已包含侧测度，截面因子另外乘入。
     *
     * 向量按侧迹基函数顺序填充，后续散布应使用同一侧的迹自由度。积分阶数不足或样本不匹配时拒绝计算。
     *
     * @param[out] out 长度为迹自由度数的局部载荷向量。
     *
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
     */
    void integrateOutwardFlux(emberfield::thermal::IntegrationView t, std::span<const double> flux, double s,
                              std::span<double> out);
    /*!
     * @brief 计算局部贡献，保留原有扩展精度乘加及上下三角对称顺序。
     *
     * @details
     * 在每个侧积分点用非负换热系数构造基函数乘积，同时将换热系数乘环境绝对温度作为右端载荷的系数。矩阵使用二次精确规则，按迹基函数次序写入对称的行主序存储。
     *
     * 两个输出都从零开始积分，并使用相同的物理权重及截面因子。发现不可表示数值时，调用者应丢弃整对局部结果。
     *
     * @param[out] matrix 容量为迹自由度数平方的行主序对流矩阵。
     * @param[out] load 长度为迹自由度数的环境温度载荷。
     *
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
     */
    void integrateConvection(emberfield::thermal::IntegrationView t, std::span<const double> h,
                             std::span<const double> ambient, double s, std::span<double> matrix,
                             std::span<double> load);
    /*!
     * @brief 将单项体源的局部载荷逐自由度并入合计。
     *
     * @details
     * 按积分表局部编号累加到已存在的 load
     * 中。每项更新后检查有限性，可在出现溢出时保留源定义和母元标识，供算例诊断定位。
     *
     * 计算保留源项迭代顺序；调用方先初始化工作向量再逐源使用。失败前的若干局部位置可能已经被更新。
     * @param[in] term 本项局部载荷，长度等于 load。
     * @param[in,out] load 当前单元合计值及更新后的结果。
     * @param[in] source 用于数值诊断的源定义标识。
     * @param[in] cell 产生本项的网格母单元。
     * @pre 两数组使用同一局部自由度顺序。
     * @note 本函数无返回值。
     * @throws emberfield::fem::EvaluationError 累加后出现非有限值。
     *
     * @code{.cpp}
     * accumulateVolumeSource(localSource, load, sourceId, cell);
     * @endcode
     */
    void accumulateVolumeSource(std::span<const double> term, std::span<double> load, const std::string& source,
                                emberfield::mesh::CellRef cell);
} // namespace emberfield::algorithms::thermal
