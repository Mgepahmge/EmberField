/**
 * @file include/Core/Algorithms/Thermal/ElementIntegration.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 计算单元导热、容量、源及自然边界局部贡献。
 *
 * @details
 * 积分按借用表的点、权重、基值或梯度累积，体项和侧项统一使用截面因子。
 * 变物性入口从同序材料样本生成冻结导热矩阵、一致容量矩阵和有向蓄热向量。
 * 对流入口同时计算局部矩阵与环境温度载荷。
 */
#pragma once
#include <Core/DataStructure/Thermal/IntegrationView.cuh>
#include <Core/DataStructure/Thermal/MaterialElement.cuh>
#include <string>

namespace emberfield::algorithms::thermal {
    /*!
     * @brief 从一个 P1 单元的积分点物性样本生成局部矩阵和焓差向量。
     *
     * @details 在同一空间求积表上用逐点材料属性离散导热项和可选的瞬态项。
     * 对应的物性样本已在候选温度下计算，瞬态的焓差端点还包含已接受旧步的积分点温度。
     *
     * @par 单元贡献
     * 设 s 为截面尺度，w_q 为几何映射后的物理权重，N_a 为局部基函数。
     * 导热矩阵累加 s*w_q*k_q 乘梯度内积，单位 W/K。瞬态的一致容量矩阵累加
     * s*w_q*Cavg_q*N_a*N_b，单位 J/K。蓄热向量累加 s*w_q*deltaH_q*N_a，单位 J。
     * 容量矩阵用于冻结系数的线性子问题。焓差向量保留候选状态相对于旧步的能量变化，
     * 在构造真实功率残差时由调用方除以实际步长。降温产生的负焓差和同温的零焓差均合法。
     *
     * @par 检查、计算与写回
     * 1. 检查单元形状、规则精度、截面尺度及本次使用的材料样本。
     * 2. 复用一个临时系数数组，依次调用导热、容量及有符号体源积分，矩阵采用行主序。
     * 3. 全部成功后才复制局部工作区到输出。形状、物性或数值失败均保留原数值输出。
     *
     * 稳态将两个瞬态输出跨度同时留空，只需要导热率和梯度。瞬态要求二次或更高精确规则，
     * 并且使用同一积分点顺序的基函数值、导热率、有效热容及焓差。
     *
     * @param[in] integration 与物性样本对应的单元体积分视图，要求预先验证几何和表内容。
     * @param[in] samples 与权重同序的已取样材料记录。
     * @param[in] sectionScale 二维厚度或三维单位尺度。
     * @param[out] conductivity 行主序导热矩阵，长度为局部自由度数的平方。
     * @param[out] capacity 行主序容量矩阵，稳态传空，瞬态与 conductivity 等长。
     * @param[out] storage 有向蓄热向量，稳态传空，瞬态长度为局部自由度数。
     * @pre 输出之间以及输入与输出之间均不重叠。
     * @return 单元状态。物性失败时附首个失败的局部求积点下标。
     * @throws std::invalid_argument 积分视图或输出形状非法，或瞬态规则精度低于二阶。
     * @throws std::bad_alloc 创建临时系数数组失败，数值输出未写入。
     *
     * @par 使用示例
     * 设 cell 是已验证的 P1 三角形体积分视图，pointSamples 是同序的瞬态样本。
     * @code{.cpp}
     * using emberfield::algorithms::thermal::integrateMaterialElement;
     * using emberfield::thermal::MaterialElementCode;
     * std::array<double, 9> conductivity{};
     * std::array<double, 9> capacity{};
     * std::array<double, 3> storage{};
     * const auto status = integrateMaterialElement(cell, pointSamples, thickness,
     *                                              conductivity, capacity, storage);
     * if (status.code_ != MaterialElementCode::ok) {
     *     reportElementFailure(cell.cell_, status);
     *     return;
     * }
     * const double firstNodeStoragePower = storage.front() / timeStep;
     * @endcode
     * thickness 为以 m 表示的正厚度，timeStep 为以 s 表示的正步长。
     * reportElementFailure 由调用方实现。
     */
    [[nodiscard]] emberfield::thermal::MaterialElementStatus
    integrateMaterialElement(emberfield::thermal::IntegrationView integration,
                             std::span<const emberfield::thermal::MaterialPointSample> samples, double sectionScale,
                             std::span<double> conductivity, std::span<double> capacity = {},
                             std::span<double> storage = {});

    /*!
     * @brief 计算单元导热刚度矩阵。
     *
     * @details
     * 设 n 为局部自由度数、Q 为积分点数、d 为物理空间维数。
     * 按点计算 K_ab += s*w_q*k_q*(grad N_a · grad N_b)，其中权重已经包含几何映射的测度。
     * 每对梯度内积使用 long double 累加，单点贡献转换为 double 后再累加到矩阵。
     * 仅计算上三角，完成后镜像至下三角，得到逐元素对称的矩阵。
     *
     * 严格正的导热率采用 W/(m·K)，输出刚度单位为 W/K。计算成本为 O(Q*n²*d)，输出必须恰有 n²
     * 项，进入时原值被清零。若所有单点贡献均为零，报告整体下溢。
     *
     * @par 计算步骤与数值边界
     * 先检验物理维数与截面尺度，再检验 k 的长度、有限性及严格正性。
     * 校验输出长度后清零 n*n 项矩阵。对每个积分点生成 s*w_q*k_q，
     * 对每个上三角自由度对求 d 个梯度分量乘积之和，再乘该点尺度。
     * 单点贡献和累加结果分别经有限性检查才写入 double 存储。
     * 任一贡献非零都会置位 nonzero，全部贡献消失时抛出单元数值异常。
     * 最后复制上三角至下三角。线性单纯形具有常值梯度，但入口按通用积分表逐点迭代，
     * 可消费逐积分点给定的导热率。
     *
     * @param[in] t 单元物理积分视图，含各点权重和物理梯度。
     * @param[in] k 逐积分点的有限正导热率。
     * @param[in] s 二维有限正厚度（m）或三维固定值 1。
     * @param[out] out 恰有 n*n 项的行主序刚度矩阵。
     * @pre 积分视图有效，样本长度等于积分点数，各输出与输入互不交叠。
     * @throws std::invalid_argument 截面尺度、样本范围、精度要求或输出长度无效。
     * @throws fem::EvaluationError 乘加非有限或全部刚度贡献消失。
     * @note 输出在计算前清零，异常时可能保存部分积分结果。
     *
     * @code{.cpp}
     * // view 和采样系数属于同一物理积分表。
     * std::vector<double> matrix(view.dofs_ * view.dofs_);
     * integrateConductivity(view, coefficients, sectionScale, matrix);
     * @endcode
     */
    void integrateConductivity(emberfield::thermal::IntegrationView t, std::span<const double> k, double s,
                               std::span<double> out);
    /*!
     * @brief 计算单元一致热容量矩阵。
     *
     * @details
     * 按点累加 M_ab += s*w_q*c_q*N_a*N_b，基函数值按 q*n+a
     * 存放。使用至少二次精确的积分规则，逐点计算上三角项并镜像到下三角，使矩阵可用于瞬态系统的容量项。
     *
     * c 为体积热容，单位 J/(m³·K)，矩阵单位 J/K。输出从零开始构建，成本
     * O(Q*n²)。正容量的全部单点贡献若均消失则报告下溢。
     *
     * @par 一致容量的构造
     * 首先验证维数、截面尺度、正体积热容样本和积分规则精度。
     * 将输出清零后按积分点遍历，每点计算 s*w_q*c_q，再与两形函数值的乘积相乘。
     * 每个上三角条目累加前后的数值均通过检查，最后镜像获得对称矩阵。
     * 该方式保留不同局部温度自由度之间的容量耦合，矩阵可由全局 CSR 组装，
     * 再用于后向 Euler 的左端和历史项 SpMV。若正容量的全部单点贡献都变为零，
     * 函数抛出带单元身份的数值下溢异常。
     *
     * @param[in] t 至少二次精确的体积分视图。
     * @param[in] c 逐积分点的有限正体积热容。
     * @param[in] s 二维有限正厚度（m）或三维固定值 1。
     * @param[out] out 恰有 n*n 项的行主序容量矩阵。
     * @pre 积分视图有效，样本长度等于积分点数，各输出与输入互不交叠。
     * @throws std::invalid_argument 截面尺度、样本范围、精度要求或输出长度无效。
     * @throws fem::EvaluationError 乘加非有限或全部容量贡献消失。
     * @note 输出在计算前清零，异常时可能保存部分积分结果。
     *
     * @code{.cpp}
     * // view 和采样系数属于同一物理积分表。
     * std::vector<double> matrix(view.dofs_ * view.dofs_);
     * integrateCapacity(view, coefficients, sectionScale, matrix);
     * @endcode
     */
    void integrateCapacity(emberfield::thermal::IntegrationView t, std::span<const double> c, double s,
                           std::span<double> out);
    /*!
     * @brief 积分有符号体热源的局部右端。
     *
     * @details
     * 在每个积分点对所有基函数累加 f_a +=
     * s*w_q*source_q*N_a，正体源表示输入热量。系数可以随积分点变化，常量也应由调用者展开成逐点样本。积分规则至少一次精确。
     *
     * 输出单位 W，恰有 n 项，先清零再依点序累加。成本 O(Q*n)。允许零源及正负抵消，不要求结果整体非零。
     *
     * @param[in] t 至少一次精确的体积分视图。
     * @param[in] source 逐积分点的有限有符号体源密度。
     * @param[in] s 二维有限正厚度（m）或三维固定值 1。
     * @param[out] out 恰有 n 项的局部载荷。
     * @pre 积分视图有效，样本长度等于积分点数，各输出与输入互不交叠。
     * @throws std::invalid_argument 截面尺度、样本范围、精度要求或输出长度无效。
     * @throws fem::EvaluationError 单点贡献或累加值非有限。
     * @note 输出在计算前清零，异常时可能保存部分积分结果。
     *
     * @code{.cpp}
     * // view 和采样系数属于同一物理积分表。
     * std::vector<double> load(view.dofs_);
     * integrateVolumeSource(view, coefficients, sectionScale, load);
     * @endcode
     */
    void integrateVolumeSource(emberfield::thermal::IntegrationView t, std::span<const double> source, double s,
                               std::span<double> out);
    /*!
     * @brief 积分规定向外热流的局部边界载荷。
     *
     * @details
     * 对侧迹函数计算 f_a -=
     * s*w_q*flux_q*N_a。正通量表示热量离开计算域，因此右端贡献取负。使用至少一次精确的侧积分规则，权重已经包含侧几何测度。
     *
     * flux 的单位为 W/m²，输出为 W。二维模型乘入物理厚度。成本 O(Q*n)，数值错误附带母单元、局部侧和积分点信息。
     *
     * @param[in] t 至少一次精确的侧积分视图。
     * @param[in] flux 逐积分点的有限有符号向外热流密度。
     * @param[in] s 二维有限正厚度（m）或三维固定值 1。
     * @param[out] out 恰有 n 项的迹载荷。
     * @pre 积分视图有效，样本长度等于积分点数，各输出与输入互不交叠。
     * @throws std::invalid_argument 截面尺度、样本范围、精度要求或输出长度无效。
     * @throws fem::EvaluationError 单点贡献或累加值非有限。
     * @note 输出在计算前清零，异常时可能保存部分积分结果。
     *
     * @code{.cpp}
     * // view 和采样系数属于同一物理积分表。
     * std::vector<double> load(view.dofs_);
     * integrateOutwardFlux(view, coefficients, sectionScale, load);
     * @endcode
     */
    void integrateOutwardFlux(emberfield::thermal::IntegrationView t, std::span<const double> flux, double s,
                              std::span<double> out);
    /*!
     * @brief 同时积分对流边界矩阵和环境温度载荷。
     *
     * @details
     * 采用 h(T-T∞) 为外向功率密度，把含未知温度的部分放在左端，矩阵 H_ab += s*w_q*h_q*N_a*N_b；环境项放在右端，f_a +=
     * s*w_q*h_q*T∞_q*N_a。两项使用相同迹积分表及至少二次精确的规则。
     *
     * h 为 W/(m²·K)，T∞ 为 K。矩阵为 W/K，载荷为 W。两个输出分别清零，按积分点顺序计算并镜像矩阵上三角。成本
     * O(Q*n²)。全零换热系数允许产生零贡献，存在正系数而全部矩阵贡献为零时报告下溢。
     *
     * @par 左端和右端的共同积分
     * 先验证截面尺度、h 与 ambient 的采样数及物理范围，两者均允许零。
     * 检查积分精度至少为二并核对矩阵和向量的长度，然后清零两个输出。
     * 对每个积分点，共同尺度为 s*w_q*h_q。
     * 每个迹基函数 a 对应一项环境载荷，共同尺度乘 T∞_q*N_a 并累加。
     * 对 b>=a 的各迹基函数对，共同尺度乘 N_a*N_b 并累加到矩阵上三角。
     * 单点乘加转换到 double 时会检查有限性，侧索引随异常一同记录。
     *
     * @par 零系数与失败情况
     * 使用 positive 跟踪任意积分点是否存在正 h，使用 nonzero 跟踪是否有非零矩阵贡献。
     * 如果所有 h 均为零，则零矩阵和零载荷是合法输出。
     * 如果有正 h 但矩阵全部单点贡献消失，则报告下溢。
     * 成功时复制上三角得到对称矩阵。调用方应以相同迹自由度映射散布两项贡献，
     * 并保证发生异常后不会单独使用其中一项已经部分写入的输出。
     *
     * @param[in] t 至少二次精确的侧积分视图。
     * @param[in] h 逐积分点的有限非负换热系数。
     * @param[in] ambient 逐积分点的有限非负环境绝对温度。
     * @param[in] s 二维有限正厚度（m）或三维固定值 1。
     * @param[out] matrix 恰有 n*n 项的行主序矩阵。
     * @param[out] load 恰有 n 项的环境温度载荷。
     * @pre 积分视图有效，样本长度等于积分点数，各输出与输入互不交叠。
     * @throws std::invalid_argument 截面尺度、样本范围、精度要求或输出长度无效。
     * @throws fem::EvaluationError 乘加非有限或正对流的全部矩阵贡献消失。
     * @note 输出在计算前清零，异常时可能保存部分积分结果。
     *
     * @code{.cpp}
     * // view 和采样系数属于同一物理积分表。
     * std::vector<double> matrix(view.dofs_ * view.dofs_);
     * std::vector<double> load(view.dofs_);
     * integrateConvection(view, h, ambient, sectionScale, matrix, load);
     * @endcode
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
