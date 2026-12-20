/**
 * @file include/Core/Operators/Sparse/System.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 启动热系统组合、温度映射和消元原语。
 *
 * @details 热系统各操作借用既有设备数组，以 128 线程的块提交到默认流，
 * 并由设备核按网格步长遍历。工作量为零时保留原输出和状态。
 * 调用方安排生产与消费的先后顺序，检查启动状态并在回读前等待完成。
 * 使用状态字的入口允许同一流程在多次提交间累计失败标记。
 * 各入口借用的缓冲区须能由当前设备访问，容量满足参数布局，写入区与只读输入独立。
 */
#pragma once
#include <Core/DataStructure/Scalar.cuh>
#include <Core/DataStructure/Solver/BlockAction.cuh>
#include <Core/DataStructure/Storage/CsrMatrix.cuh>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace emberfield::operators::system {

    /*!
     * @brief 在设备温度向量上原位施加离散规定温度。
     *
     * @details 稀疏约束列表直接覆盖列出的全局温度分量，要求索引互异，避免并行写冲突。
     *
     * @param[in] count 约束条目数。
     * @param[in] ids 互异且有效的全局温度自由度。
     * @param[in] g 与 ids 同序的规定值，单位 K。
     * @param[in,out] x 被投影的设备温度向量。
     * @pre 约束编号互异并落在 x 的有效范围内。
     */
    void project(std::size_t count, const std::uint64_t* ids, const double* g, double* x);

    /*!
     * @brief 并行检查全场绝对温度及稀疏规定值的一致性。
     *
     * @details 本次提交同时检查全场有限非负及规定位置精确相等。count 为零时只检查全场。失败用调用方的共享状态字返回。
     *
     * @param[in] n 温度向量长度。
     * @param[in] x 设备绝对温度，单位 K。
     * @param[in] count 稀疏约束数，范围 0 到 n。
     * @param[in] dofs 长度为 count 的有效温度索引。
     * @param[in] values 同序的有限非负规定温度。
     * @param[in,out] flag 已清零的设备状态字。
     * @pre count 不大于 n，全部约束编号落在 x 的有效范围内。
     */
    void temperature(std::size_t n, const double* x, std::size_t count, const std::uint64_t* dofs, const double* values,
                     int* flag);

    /*!
     * @brief 检查热系统 CSR 的列顺序、显式对角及系数有限性。
     *
     * @details 要求已经通过存储结构检查。此处验证列严格递增、全对角槽及界内数值有限，供热系统组合与消元借用。
     *
     * @param[in] n 矩阵阶数。
     * @param[in] rp 已验证的 n+1 项 CSR 行偏移。
     * @param[in] ci 已验证范围的原 CSR 列号。
     * @param[in] v 原 CSR 系数。
     * @param[in,out] flag 检查前清零，任一行失败时置 1。
     * @pre CSR 的偏移及列范围已经通过存储检查。
     */
    void canonical(std::size_t n, const std::int64_t* rp, const std::int64_t* ci, const double* v, int* flag);

    /*!
     * @brief 检查设备热系统向量的每个分量是否有限。
     *
     * @details 使用设备状态汇总非有限分量。调用方可在同一流程中保留既有失败位。
     *
     * @param[in] n 分量数。
     * @param[in] x 设备向量。
     * @param[in,out] flag 检查前清零，失败时置 1。
     */
    void finiteVector(std::size_t n, const double* x, int* flag);

    /*!
     * @brief 逐项比较同长度的 64 位 CSR 结构数组。
     *
     * @details 比较两个等长索引数组中相同位置上的整数。
     *
     * @par 检查整组 CSR 模式
     * 对两份同阶且条目数一致的 CSR，先比较 n+1 项行偏移，再比较全部列号。
     * 两次提交共用同一个初始为零的 flag，中间保留已记录的失败。
     * 这保证通过检查的同一数值槽有相同的行列坐标，可用于组合空间和容量数值。
     * 数值数组由后续运算消费，模式检查只读取索引。
     *
     * @param[in] n 待比较条目数。
     * @param[in] a 第一份设备结构数组。
     * @param[in] b 第二份设备结构数组。
     * @param[in,out] flag 比较前由调用方初始化，可跨同一次检查的两次启动累计。
     */
    void equalPattern(std::size_t n, const std::int64_t* a, const std::int64_t* b, int* flag);

    /*!
     * @brief 逐槽构造后向 Euler 左端与供历史项乘法使用的缩放容量。
     *
     * @details 对相同 CSR 模式的空间矩阵和容量矩阵执行逐槽组合。
     *
     * @par 写入及复用
     * mass 接收 M/dt，用于后续历史项乘法。out 接收 K+M/dt，用于准备左端及约束消元。
     * 调用方提前核对模式和设备，并在改变时间步时从原容量重新准备 mass。
     * 非有限缩放、加和结果或非零缩放为零均设置 flag。异常标志出现时目标可能已写入。
     *
     * @par 时间步与矩阵使用顺序
     * 在每个存储槽中保留 K 的原值，先以当前实际步长计算 M/dt，
     * 再写出待约束消元的 A=K+M/dt。缩放容量和系统矩阵需要两份独立数值存储。
     * 例如较短的末步改变 dt 时，调用方从原始 M 重新生成缩放容量，
     * 以同一份 M/dt 参与历史项乘法，并使用同一次组合生成的左端。
     * 整个操作为逐槽线性遍历，不改变行偏移或列号。
     *
     * @param[in] n CSR 数值槽数。
     * @param[in] spatial 已准备的未消元空间系数。
     * @param[in,out] mass 进入时保存原始容量，退出时保存容量除以步长。
     * @param[in] dt 有限严格为正的实际时间步长。
     * @param[out] out 接收同结构的空间和缩放容量系数之和。
     * @param[in,out] flag 清零的设备状态字。
     * @pre dt 有限且为正，三个数值数组分别对应同一 CSR 模式的同一槽位。
     */
    void combine(std::size_t n, const double* spatial, double* mass, double dt, double* out, int* flag);

    /*!
     * @brief 把当前外载原位叠加到后向 Euler 历史右端。
     *
     * @details 原位叠加当前外载，完成后可直接在同一流提交消元。调用方验证更新值对应的状态。
     *
     * @param[in] n 自由度数。
     * @param[in] load 当前时间步的全局外载。
     * @param[in,out] rhs 输入为历史项，输出为未消元完整右端。
     * @param[in,out] flag 预先清零的设备状态，非有限时置 1。
     */
    void addLoad(std::size_t n, const double* load, double* rhs, int* flag);

    /*!
     * @brief 按原 CSR 槽逐行执行规定温度消元，并写出右端。
     *
     * @details 用完整原系统计算施加约束后的右端。
     *
     * @par 写入范围
     * 自由行的右端减去原系数与规定温度的乘积，约束行直接写规定温度。
     * 提供 out 时同时写同模式左端，清零约束耦合并写入单位约束行。
     * 固定左端及掩码的后续时间步可传空 out，仅更新右端。
     *
     * @par 依赖与状态
     * 调用者保留未消元的矩阵和载荷，并在任务前清零状态字。
     * 校正、累加及输出遇到非有限值会设置 flag。该标志确认成功后才能发布结果。
     *
     * @par 自由行与约束行
     * 对自由行 r，按原 CSR 槽遍历，遇到受约束列 c 就从原右端扣除 A_rc*g[c]。
     * 例如原右端为 10、该列系数为 −2、规定值为 3，修正后为 16。
     * 同时输出左端时，自由行保留自由列，约束列清零。约束行的对角槽取 1，
     * 其余槽清零，右端直接取 g[r]。原 CSR 必须存在全部对角槽。
     * 仅更新右端时输入仍使用未消元的原始数值，以保留 A_rc。
     * 采用相同步长、未消元左端及约束掩码的后续时间步可复用已消元左端，
     * 用新的未消元右端和规定值再次计算右端校正。
     *
     * @param[in] n 矩阵阶数。
     * @param[in] rp 原 CSR 偏移。
     * @param[in] ci 原 CSR 列号。
     * @param[in] old 未消元矩阵数值。
     * @param[in] oldRhs 未消元的全局右端。
     * @param[in] mask 长度为 n 的约束掩码。
     * @param[in] g 按全局行定位的设备规定值。
     * @param[out] out 可空的消元矩阵数值输出，保留原 CSR 槽布局。
     * @param[out] rhs 长度为 n 的消元右端。
     * @param[in,out] flag 预先清零的设备数值状态。
     * @pre 输入是带全对角槽的规范 CSR，所有约束索引有效，输出与输入独立。
     */
    void eliminate(std::size_t n, const std::int64_t* rp, const std::int64_t* ci, const double* old,
                   const double* oldRhs, const unsigned char* mask, const double* g, double* out, double* rhs,
                   int* flag);

    /*!
     * @brief 组合已按同一 CSR 模式对齐的导热与对流数值。
     *
     * @param[in] n 两个矩阵共有的 CSR 数值槽数。
     * @param[in] conductivity 本轮导热数值。
     * @param[in] convection 本步对流数值。
     * @param[out] spatial 接收逐槽之和。
     * @param[in,out] flag 已清零的设备状态字，任一和非有限时置为非零。
     * @pre CSR 结构逐项相同。数值数组位于当前设备且覆盖 n 项，输出与输入独立。
     * @note 默认流异步提交，n 为零时直接返回。调用方检查执行及状态后使用输出。
     */
    void combineSpatial(std::size_t n, const double* conductivity, const double* convection, double* spatial,
                        int* flag);

    /*!
     * @brief 原地形成真实残差，并将自由行复制到独立工作向量。
     *
     * @param[in] n 全局自由度数。
     * @param[in] temperature 已投影规定温度的候选值。
     * @param[in] load 本步固定外载，单位 W。
     * @param[in] storage 节点焓差向量，单位 J，稳态为空。
     * @param[in] timeStep 瞬态的实际正有限步长，单位 s，稳态忽略。
     * @param[in] constrained 非零项标记规定温度行。
     * @param[in] prescribed 以全局自由度为索引的规定温度表，只读取受约束项。
     * @param[in,out] full 初值为当前空间矩阵乘积，完成后保存全部节点的未消元残差。
     * @param[out] free 自由行残差，受约束项置零。
     * @param[in,out] flag 已清零的设备状态字，温度或残差检查失败时置为非零。
     * @pre 各非空数据数组在当前设备覆盖 n 项，输出互不重叠且与其他输入独立。
     * @note 默认流异步提交，n 为零时直接返回。数值异常也可能写入输出。
     */
    void candidateResidual(std::size_t n, const double* temperature, const double* load, const double* storage,
                           double timeStep, const unsigned char* constrained, const double* prescribed, double* full,
                           double* free, int* flag);
    /*!
     * @brief 更新自由行温度并同步返回是否发生变化。
     *
     * @details 对自由行计算 current + omega*(linear-current)，omega 为 1 时直接复制 linear。
     * 逐项比较更新后的双精度值与原值，任一变化都会置位标志。规定行保留已投影温度。
     * 默认流完成后回读一个状态字，n 为零时直接返回 false，不访问缓冲。
     *
     * @param[in] n 全局节点数。
     * @param[in] linear 已验证的线性候选温度。
     * @param[in] constrained 约束掩码。
     * @param[in] omega 松弛系数，范围 (0,1]。
     * @param[in,out] current 已投影的当前候选温度。
     * @param[out] changed 借用一个设备整数，由入口清零。
     * @return 至少一个自由行发生变化时返回 true。
     * @pre 数组位于当前设备且覆盖 n 项，写入区独立。非空批的 changed 恰有一个元素。
     * @throws CudaError 清零、CUDA 启动或状态回读失败，current 可能已写入。
     */
    bool relaxTemperature(std::size_t n, const double* linear, const unsigned char* constrained, double omega,
                          double* current, CudaBuffer<int>& changed);
} // namespace emberfield::operators::system
