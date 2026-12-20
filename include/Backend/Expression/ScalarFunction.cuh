/**
 * @file include/Backend/Expression/ScalarFunction.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 提供可复用的一元分段函数及其设备副本。
 *
 * @details ScalarFunction 在构造时准备只读主机程序，提供单点求值、常量查询和有限断点查询。
 * 需要在 GPU 上计算时，可显式上传到当前设备，取得独立的 DeviceScalarFunction。
 * 后者复用已上传的数据，既能同步执行设备批次，也能向调用方的 kernel 借出只读视图。
 *
 * @see emberfield::ScalarFunction
 * @see emberfield::DeviceScalarFunction
 */
#pragma once
#include <Core/DataStructure/Storage/CudaBuffer.cuh>
#include <Core/Operators/Expression/Evaluate.cuh>
#include <optional>

namespace emberfield {
    class DeviceScalarFunction;

    /**
     * @class emberfield::ScalarFunction
     * @brief 持有可反复求值的一元实数函数。
     *
     * @details 本类面向需要反复取样的调用方。构造时解析默认公式及各段公式，检查区间和求值容量，
     * 并将能在准备阶段算出的常量子式折叠。构造成功后，主机程序拥有全部指令和元数据，
     * 形参名、公式文本及分段定义数组均可释放。后续求值直接使用已准备的数据。
     *
     * @par 公式选择与状态处理
     * 每个显式区间包含左端点、排除右端点。相邻区间的公共端点归后段，间隙及区间外由默认公式
     * 覆盖。无显式分段时，对全部有限输入使用默认公式。若该公式已折叠成常量，
     * constantValue 可直接提取数值。构造失败以异常报告；evaluate 则返回选中公式的状态，
     * 调用方应先检查状态，再读取数值并验证其物理取值范围。
     *
     * @par 复用与所有权
     * 主机程序在对象生命周期内保持只读，可对同一对象反复调用 evaluate。
     * 复制构造会复制主机程序。breakpoints 借出的视图须在原对象存活期间使用。
     * upload 可按需为当前 CUDA 设备创建独立副本。同一设备上可复用一次上传的结果；
     * 如需在另一设备上执行，应在该设备为当前设备时另行上传。主机对象可先于设备副本销毁。
     *
     * @par 使用示例
     * @code{.cpp}
     * const emberfield::expression::SegmentDefinition segments[]{
     *     {300.0, 500.0, "15 + 0.02 * (T - 300)"}
     * };
     * const emberfield::ScalarFunction conductivity("T", "15", segments);
     * const auto inside = conductivity.evaluate(400.0);
     * const auto atRight = conductivity.evaluate(500.0);
     * if (inside.status == emberfield::expression::Status::ok &&
     *     atRight.status == emberfield::expression::Status::ok) {
     *     // 区间内得到 17，右端点使用默认公式得到 15。
     * }
     *
     * const emberfield::ScalarFunction capacity("T", "2 * 450");
     * if (const auto constant = capacity.constantValue()) {
     *     const double value = *constant;
     *     // 在多次组装中复用已折叠的数值 900。
     * }
     * @endcode
     *
     * @see emberfield::expression::compile
     * @see emberfield::expression::Status
     */
    class ScalarFunction {
    public:
        /*!
         * @brief 准备形参、默认式和可选的分段公式。
         *
         * @details 校验输入并生成独立的主机程序。各段均须通过语法检查，
         * 其中可能只在实际取样时遇到的数值错误由 evaluate 或设备求值报告。
         * 允许的运算、函数及容量见 expression::compile。
         *
         * @param[in] argument 非空且仅由 ASCII 字母组成的形参名，区分大小写，不可与内置名称重名。
         * @param[in] fallback 未命中分段时执行的非空公式。无分段时用于全部有限输入。
         * @param[in] segments 按左端点递增、互不重叠的左闭右开区间及其公式，允许留空隙。
         * 仅首段左端点可为负无穷，仅末段右端点可为正无穷。
         * @throws std::invalid_argument 形参、公式语法、区间或准备容量不符合约定。
         * @throws std::domain_error 无显式分段，且默认公式不依赖形参但无法得到有限实数值。
         *
         * @see emberfield::expression::compile
         */
        ScalarFunction(std::string_view argument, std::string_view fallback,
                       std::span<const expression::SegmentDefinition> segments = {});

        /*!
         * @brief 从已准备的表达式复制主机执行程序。
         *
         * @details
         * 复用准备阶段生成的指令、分段索引和常量折叠结果。构造完成后函数拥有独立的主机程序，可直接求值，也可交给设备计划上传。输入对象只在构造期间借用。
         *
         * @param[in] prepared 已校验并完成常量折叠的表达式。
         * @throws std::bad_alloc 复制程序所需的主机内存分配失败。
         */
        explicit ScalarFunction(const expression::PreparedFunction& prepared);

        /*!
         * @brief 在主机执行一次标量求值。
         *
         * @details 检查形参值是否有限，然后选取公式。常量直接返回，指令段从头解释执行，
         * 遇到首个数值错误即停止。计算只读取已准备的程序，无需调用方提供工作区。
         *
         * @param[in] input 形参值。
         * @return 状态及成功时的有限实数值。非有限输入返回 Status::invalidInput。
         * 公式中的定义域错误或非有限结果分别返回 Status::domain 或 Status::nonFinite。
         */
        [[nodiscard]] expression::Result evaluate(double input) const noexcept;

        /*!
         * @brief 读取已经折叠的全域常量。
         *
         * @details 只检查程序表示。即使多个分段恰好取相同数值，也不会在此处合并判断。
         * @return 无显式区间且默认式为常数时返回数值，其余情况返回空。
         */
        [[nodiscard]] std::optional<double> constantValue() const noexcept;

        /*!
         * @brief 借出可用于时间事件的唯一有限端点序列。
         *
         * @details 保留分段的所有有限边界，共享端点只出现一次。
         * 这些位置可作为取样或时间推进的候选事件，端点处是否连续取决于公式本身。
         *
         * @return 严格递增的端点视图，无有限端点时为空。视图有效期截至本对象销毁。
         */
        [[nodiscard]] std::span<const double> breakpoints() const noexcept;

        /*!
         * @brief 在当前 CUDA 设备生成独占程序副本。
         *
         * @details 在当前设备准备指令和区间数组，将默认公式描述按值保存。有限断点留在主机。
         * 每次调用独立上传，可保留返回对象供多个批次使用。
         *
         * @return 可独立于主机对象使用的设备所有者。
         * @throws CudaError 设备查询、分配或传输失败。
         */
        [[nodiscard]] DeviceScalarFunction upload() const;

    private:
        const expression::Program program_; //!< 供求值及上传借用的主机程序。
    };

    /**
     * @class emberfield::DeviceScalarFunction
     * @brief 持有一个指定设备上的只读表达式程序。
     *
     * @details ScalarFunction::upload 在当前设备上构造本对象，复制指令及分段数组，
     * 同时保存默认公式描述和设备编号。上传完成后，设备副本可独立使用。设备数组随
     * 对象析构释放。本类型不可复制或移动。
     *
     * @par 批量求值与缓冲复用
     * evaluateBatch 接收同一设备上的等长 Global 缓冲区。非空批次在对象所属设备的
     * 默认流上求值，同步返回后，输出可以在设备上继续使用或复制回主机。程序和缓冲区
     * 可以重复使用，每次调用按输入下标写入状态和数值。一个样本的定义域错误不会中止
     * 其他样本；若 CUDA 调用抛出异常，则不能把输出当作一次完整批次使用。
     *
     * @par 自定义 kernel 与借用周期
     * view 返回含设备地址的轻量视图，可按值传给自定义 kernel，再用 expression::evaluate
     * 计算单个输入。该路径由调用方选择执行设备、安排流依赖并检查 kernel 的完成状态。
     * 在所有使用该视图的 kernel 完成前须保留本对象，包括启动函数已经返回的异步情况。
     *
     * @par 使用示例
     * @code{.cpp}
     * const emberfield::ScalarFunction conductivity("T", "15 + 0.02 * (T - 300)");
     * const auto deviceFunction = conductivity.upload();
     * const double temperatures[]{300.0, 350.0, 400.0};
     * emberfield::CudaBuffer<double> input{std::span<const double>(temperatures)};
     * emberfield::expression::Result samples[3]{};
     * emberfield::CudaBuffer<emberfield::expression::Result> output(input.size());
     *
     * deviceFunction.evaluateBatch(input, output);
     * output.copyToHost(samples);
     * for (const auto& sample : samples) {
     *     if (sample.status == emberfield::expression::Status::ok) {
     *         const double value = sample.value;
     *         // 将有效样本交给后续物理检查或组装。
     *     }
     * }
     * @endcode
     *
     * @see emberfield::expression::ProgramView
     * @see emberfield::expression::evaluate
     */
    class DeviceScalarFunction {
    public:
        /*!
         * @brief 借出当前所有者的设备程序视图。
         *
         * @details 按值返回数组地址及公式元数据。获取视图无需设备切换、传输或同步。
         * 在自定义 kernel 中使用前，由调用方选择 deviceId 返回的设备。
         *
         * @return 可传给设备求值入口的只读视图，所有读操作完成前须保留本对象。
         */
        [[nodiscard]] expression::ProgramView view() const noexcept;

        /*!
         * @brief 返回持有程序的 CUDA 设备编号。
         * @return 上传时的设备编号。
         */
        [[nodiscard]] int deviceId() const noexcept { return device_; }

        /*!
         * @brief 在程序所属设备同步求值整个批次。
         *
         * @details 先检查两侧长度，相同且均为空时直接返回。对非空批次校验存储策略和设备归属，
         * 临时选择程序所属设备，再在其默认流启动并等待求值完成。作用域退出时尝试恢复
         * 调用线程原先的设备。正常返回时每项输出对应同下标的输入，应逐项检查状态。
         *
         * @param[in] input 包含本批形参值的 Global 设备缓冲区。
         * @param[out] output 与 input 等长的 Global 设备缓冲区，接收每项数值状态及结果。
         * @pre 非空批次的输入输出与程序位于同一设备，输入已对默认流可见，
         * 输出与输入和程序存储互不重叠，调用期间没有冲突访问。
         * @throws std::invalid_argument 长度不匹配，或非空缓冲区的设备归属或存储策略不匹配。
         * @throws CudaError 查询或选择设备、启动或同步失败。输出可能只写入了一部分。
         */
        void evaluateBatch(const CudaBuffer<double>& input, CudaBuffer<expression::Result>& output) const;

        /*!
         * @brief 禁止从已有所有者复制构造设备函数。
         */
        DeviceScalarFunction(const DeviceScalarFunction&) = delete;

        /*!
         * @brief 转移设备程序所有权，保留底层数组地址。
         * @param[in,out] other 源所有者。转移后仅可析构，原视图的生命周期由新所有者延续。
         */
        DeviceScalarFunction(DeviceScalarFunction&& other) noexcept = default;

        /*!
         * @brief 禁止用另一实例覆盖当前设备程序。
         */
        DeviceScalarFunction& operator=(const DeviceScalarFunction&) = delete;

    private:
        friend class ScalarFunction;
        /*!
         * @brief 保存当前设备编号并复制程序数组。
         *
         * @details 按成员构造顺序上传指令和分段。后续步骤失败时，已构造的缓冲随异常展开释放。
         *
         * @param[in] program 待上传的已验证主机程序，构造期间借用。
         * @throws CudaError 查询设备、分配设备缓冲或传输失败。
         */
        explicit DeviceScalarFunction(const expression::Program& program);

        int device_; //!< 构造时选择的设备。
        CudaBuffer<expression::Instruction> instructions_; //!< 设备指令数组。
        CudaBuffer<expression::Segment> segments_; //!< 设备分段数组。
        expression::CodeRange fallback_; //!< 默认表达式描述。
    };
} // namespace emberfield
