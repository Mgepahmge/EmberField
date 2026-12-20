/**
 * @file include/Frontend/ResourceLimits.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 汇总 Frontend 运行的分阶段限额和算例输出预算覆盖项。
 *
 * @details
 * 可直接构造配置，也可由资源限额文件加载。运行入口把其中的网格、算例、有限元和组装限额传给各阶段，输出覆盖则在文档校验前应用。
 */
#pragma once
#include <Backend/Case/Assembly.cuh>
#include <Backend/Case/ComputeLimits.cuh>
#include <Backend/Case/PreparationOptions.cuh>
#include <Backend/FEM/Space/Space.cuh>
#include <Frontend/IO/Mesh/Msh.cuh>
#include <optional>

/**
 * @brief 完整算例运行的组合策略，不改变各计算组件的独立接口。
 */
namespace emberfield::problem {
    /**
     * @struct emberfield::problem::OutputLimitOverrides
     * @brief 保存逐字段替换算例输出预算的可选值。
     *
     * @details
     * 有值的字段直接取代算例对应预算，可增大也可减小上限。空字段沿用算例值。各项分别约束顶点、单元、缓存、帧、监测或输出字节数。批大小、发布间隔和字段列表仍取对应的算例设置。
     */
    struct OutputLimitOverrides {
        std::optional<std::size_t> maxPoints_; //!< 活动输出顶点上限。
        std::optional<std::size_t> maxCells_; //!< 活动输出单元上限。
        std::optional<std::size_t> maxHostBytes_; //!< 后处理主机缓存字节上限。
        std::optional<std::size_t> maxDeviceBytes_; //!< 后处理设备缓存字节上限。
        std::optional<std::size_t> maxFrames_; //!< 保存帧数上限。
        std::optional<std::size_t> maxMonitors_; //!< 监测条目上限。
        std::optional<std::uint64_t> maxOutputBytes_; //!< 输出文件总字节上限。

        /*!
         * @brief 在目标预算原位应用显式覆盖项。
         *
         * @details
         * 逐字段读取已配置的覆盖值，缺省字段保留目标旧值。零值也会写入，取值及与算例规模的相容性由后续文档校验处理。
         *
         * @param[in,out] limits 提供现有预算并接收覆盖后的值。
         */
        void applyTo(OutputLimits& limits) const noexcept {
            limits.maxPoints_ = maxPoints_.value_or(limits.maxPoints_);
            limits.maxCells_ = maxCells_.value_or(limits.maxCells_);
            limits.maxHostBytes_ = maxHostBytes_.value_or(limits.maxHostBytes_);
            limits.maxDeviceBytes_ = maxDeviceBytes_.value_or(limits.maxDeviceBytes_);
            limits.maxFrames_ = maxFrames_.value_or(limits.maxFrames_);
            limits.maxMonitors_ = maxMonitors_.value_or(limits.maxMonitors_);
            limits.maxOutputBytes_ = maxOutputBytes_.value_or(limits.maxOutputBytes_);
        }
    };

    /**
     * @struct emberfield::problem::ResourceLimits
     * @brief 汇总从读入算例到发布结果所需的各阶段限额。
     *
     * @details
     * 继承的 case_、space_、preparation_ 和 assembly_
     * 分别提供算例读入与绑定、编号、几何及条件准备和组装所需的配置。mesh_ 控制 MSH 读入，output_
     * 在算例校验前覆盖对应输出预算。默认构造沿用模块默认值，并让输出覆盖全部缺省。每项限额按所属阶段的计量单位独立应用。
     *
     * @par 使用示例
     *
     * @code{.cpp}
     * #include <Frontend/Run.cuh>
     *
     * int runWithFrameBudget(const std::filesystem::path& input, const std::filesystem::path& output) {
     *     emberfield::problem::ResourceLimits limits;
     *     limits.mesh_.maxRecords_ = 5000000;
     *     limits.output_.maxFrames_ = 128;
     *     return emberfield::problem::runCase(input, output, nullptr, limits);
     * }
     * @endcode
     */
    struct ResourceLimits : CaseComputeLimits {
        io::MshLimits mesh_; //!< MSH输入预算。
        OutputLimitOverrides output_; //!< 验证算例之前应用的输出预算覆盖。
    };
} // namespace emberfield::problem
