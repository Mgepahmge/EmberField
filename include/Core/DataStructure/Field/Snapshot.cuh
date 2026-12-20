/**
 * @file include/Core/DataStructure/Field/Snapshot.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义结果帧及其共享网格与采样信息。
 *
 * @details 每帧单独持有点场和单元场，共享静态输出网格。步号、可选物理时刻及采样类别随帧传递，
 * 供结果发布端组织稳态输出或瞬态序列。
 */
#pragma once
#include <Core/DataStructure/Field/Grid.cuh>
#include <memory>
#include <optional>

namespace emberfield::field {
    /**
     * @enum SampleKind
     * @brief 区分给定初态与求解流程接受的状态。
     * @details 发布流程设置类别，供消费者解释帧的来源。
     */
    enum class SampleKind {
        Initial, //!< 初始状态采样。
        Accepted //!< 已接受的求解状态采样。
    };

    /**
     * @class emberfield::field::FieldSnapshot
     * @brief 在只读共享网格上持有一次采样的点场和单元场。
     *
     * @details 点场第 i 个元组对应网格第 i 个点，单元场按相同方式与输出单元对齐。
     * 每种关联分别使用一套名称空间，包含该关联的网格身份数组及帧数据。因而同关联中
     * 静态标识和动态场必须使用不同名称，点场与单元场可使用相同名称。
     *
     * 快照由发布流程提供步号、物理时刻和采样类别。构造校验枚举值以及已提供时刻的有限性，
     * 初态与接受态的采样顺序由发布流程确定。稳态发布可使用空时刻。
     *
     * @par 生命周期
     * 快照复制时共享静态网格并深复制两组场数组。场访问器返回借用视图，
     * 调用方须在对应快照的底层存储仍有效期间使用。复制 grid() 返回的共享指针可单独保留网格。
     *
     * @par 使用示例
     * 示例接收已验证的网格，要求其点身份数组未占用名称 temperature。
     * @code{.cpp}
     * void prepareInitialSample(std::shared_ptr<const emberfield::field::VisualizationGrid> grid) {
     *     using namespace emberfield::field;
     *     const auto points = grid->pointCount();
     *     NumericArray temperature{"temperature", 1, points, "K", std::vector<double>(points, 300.0)};
     *     const FieldSnapshot initial(grid, 0, 0.0, SampleKind::Initial, {temperature}, {});
     *     const auto pointFields = initial.pointFields();
     *     const auto retainedGrid = initial.grid();
     * }
     * @endcode
     */
    class FieldSnapshot {
    public:
        /*!
         * @brief 接管采样数据并校验其与共享网格的对应关系。
         *
         * @details 先检查网格引用与采样信息，再按点和单元分别验证动态数组。
         * 校验使用同关联静态身份数组的名称作为已占用名称，并将动态元组数与网格对应计数比较。
         *
         * @param[in] grid 已验证的只读网格，须持有有效对象。
         * @param[in] step 发布流程赋予的物理步号。
         * @param[in] time 可选物理时刻，单位为秒。提供时须为有限值。
         * @param[in] kind 初态或求解流程接受态。
         * @param[in] points 与输出点一一对应的场数组。
         * @param[in] cells 与输出单元一一对应的场数组。
         *
         * @throws std::invalid_argument 网格为空、时刻非有限、类别非法或场数组内容、元组数、名称不合要求。
         * @throws std::length_error 数值数组的载荷字节数无法表示。
         * @throws std::bad_alloc 校验期间分配临时存储失败。
         */
        FieldSnapshot(std::shared_ptr<const VisualizationGrid> grid, std::uint64_t step, std::optional<double> time,
                      SampleKind kind, std::vector<NumericArray> points, std::vector<NumericArray> cells);

        /*!
         * @brief 访问网格共享指针。
         * @return 快照持有的共享指针的常量引用。
         */
        const std::shared_ptr<const VisualizationGrid>& grid() const noexcept { return grid_; }

        /*!
         * @brief 查询发布步号。
         * @return 构造时提供的物理步号。
         */
        std::uint64_t step() const noexcept { return step_; }

        /*!
         * @brief 查询采样时刻。
         * @return 秒制物理时刻，未提供时返回 std::nullopt。
         */
        std::optional<double> time() const noexcept { return time_; }

        /*!
         * @brief 查询采样类别。
         * @return 构造时提供的采样类别。
         */
        SampleKind kind() const noexcept { return kind_; }

        /*!
         * @brief 借用点场。
         * @return 与网格点编号对应的场数组视图。
         */
        std::span<const NumericArray> pointFields() const noexcept { return pointFields_; }

        /*!
         * @brief 借用单元场。
         * @return 与网格单元编号对应的场数组视图。
         */
        std::span<const NumericArray> cellFields() const noexcept { return cellFields_; }

    private:
        std::shared_ptr<const VisualizationGrid> grid_; //!< 不可变网格。
        std::uint64_t step_{}; //!< 物理步号。
        std::optional<double> time_; //!< 秒制瞬态时间。
        SampleKind kind_{}; //!< 初态或接受态。
        std::vector<NumericArray> pointFields_; //!< 拥有节点场。
        std::vector<NumericArray> cellFields_; //!< 拥有单元场。
    };
} // namespace emberfield::field
