/**
 * @file include/Core/DataStructure/Field/Grid.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 定义结果发布使用的静态网格与带类型的主机数值数组。
 *
 * @details 网格保存输出点、单元连接及随网格共享的身份数据。NumericArray 统一存放点数据、单元数据和全局元数据。
 * 文件编码由调用方根据连接布局和数组标量类型完成。
 */
#pragma once
#include <Core/DataStructure/Mesh/Mesh.cuh>
#include <variant>

/**
 * @namespace emberfield::field
 * @brief 表示结果发布所需的静态网格、数值数组与采样快照。
 */
namespace emberfield::field {
    /**
     * @struct emberfield::field::NumericArray
     * @brief 保存命名的多分量数组及其原始标量类型。
     *
     * @details 形状由元组数和每元组分量数共同描述。数据按元组连续排列，第 i 个元组的第 j 个分量
     * 位于 i * components_ + j。数组变体保留有符号整数、无符号整数和双精度标量，
     * 可用 64 位整数精确传递持久标签。unit_ 是随结果发布的文本，默认值 "1" 表示无量纲。
     *
     * 该结构允许调用方逐项填充。发布前调用 validate() 检查名称、单位、形状与浮点值。
     * 点数组与单元数组各自的元组数和名称唯一性由承载它们的网格或快照检查。
     *
     * @par 使用示例
     * @code{.cpp}
     * emberfield::field::NumericArray temperature{
     *     "temperature", 1, 3, "K", std::vector<double>{300.0, 310.0, 320.0}};
     * temperature.validate();
     * const auto bytes = temperature.sizeBytes();
     * @endcode
     */
    struct NumericArray {
        std::string name_; //!< 稳定数组名。
        std::uint32_t components_{1}; //!< 每元组分量数。
        std::uint64_t tuples_{}; //!< 元组数。
        std::string unit_{"1"}; //!< SI单位或无量纲1。
        std::variant<std::vector<std::uint8_t>, std::vector<std::uint32_t>, std::vector<std::int64_t>,
                     std::vector<std::uint64_t>, std::vector<double>>
            values_; //!< AoS扁平数组。
        /*!
         * @brief 校验名称、单位、数组形状及双精度载荷。
         *
         * @details 先检查名称非空，并验证名称与单位的文本编码。随后使用受检乘法计算
         * 期望元素数 tuples_ * components_，要求分量数为正，且实际变体长度与期望值一致。
         * 当变体为 double 时逐项检查有限性。零元组对应空数组，仍须提供正分量数。
         * 末尾调用 sizeBytes() 确认实际载荷字节数可表示。
         *
         * @throws std::invalid_argument 名称为空、文本非法、分量数为零、形状积溢出、长度不匹配或双精度值非有限。
         * @throws std::length_error 实际载荷字节数超出 std::uint64_t 的表示范围。
         */
        void validate() const;
        /*!
         * @brief 计算当前变体持有的数值载荷字节数。
         *
         * @details 按实际元素个数乘以变体标量类型的 sizeof 计算，适用于已经填充载荷但尚未校验形状的数组。
         * @return 数值载荷的字节数。
         * @throws std::length_error 字节数超出 std::uint64_t 的表示范围。
         */
        std::uint64_t sizeBytes() const;
    };

    /*!
     * @brief 校验文本是否可作为 XML 字符数据表达。
     *
     * @details 逐个解码 UTF-8 序列并检查所得码点是否位于 XML 允许的字符范围。
     * 允许空字符串以及合法的 XML 文本字符，转义工作由输出编码器负责。
     *
     * @param[in] value 待校验的 UTF-8 字符串视图。
     * @throws std::invalid_argument UTF-8 序列非法或字符超出 XML 允许范围。
     */
    void validateText(std::string_view value);

    /**
     * @class emberfield::field::VisualizationGrid
     * @brief 持有结果帧共同使用的静态点、单元、来源标识与全局元数据。
     *
     * @details 点和单元按输出顺序连续编号。单元 i 的连接位于
     * [offsets_[i], offsets_[i + 1])，连接项指向零基输出点。layouts_[i] 保存该行的单元布局，
     * 连接中的节点次序遵循该布局的局部节点顺序。编码器可直接按单元遍历，也可按文件需要写出各行的末端偏移。
     *
     * 点身份数组与点坐标逐项对齐，单元身份数组与布局逐项对齐。全局元数据有独立形状，
     * 适合保存跨多个点或单元共享的属性。三组数组分别维护名称唯一性。
     * FieldSnapshot 可通过共享所有权复用同一静态网格。
     *
     * @par 生命周期
     * 构造接管输入容器并验证布局。访问器借出只读视图，调用方须在底层存储仍有效期间使用它们。
     * 网格按值复制会复制各个容器，可通过 std::shared_ptr<const VisualizationGrid> 共享网格。
     *
     * @par 使用示例
     * @code{.cpp}
     * using emberfield::field::VisualizationGrid;
     * using emberfield::mesh::CellFamily;
     * using emberfield::mesh::ElementType;
     *
     * const ElementType triangle{CellFamily::Triangle, 2, 3, 1, "complete"};
     * const VisualizationGrid grid(
     *     {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
     *     {0, 3}, {0, 1, 2}, {triangle}, {}, {}, {});
     * const auto offsets = grid.offsets();
     * const auto firstCell = grid.connectivity().subspan(offsets[0], offsets[1] - offsets[0]);
     * @endcode
     */
    class VisualizationGrid {
    public:
        /*!
         * @brief 接管并验证用于结果发布的网格。
         *
         * @details 要求至少一个点和一个单元。坐标必须有限，偏移从零开始并严格递增，
         * 最后一个偏移等于连接总长度。各行必须与对应布局声明的固定节点数一致，
         * 连接项必须落在点数组范围内。随后校验各组数值数组的形状和组内名称。
         * 点身份数组必须逐点对应，单元身份数组必须逐单元对应。
         *
         * @param[in] points 输出点位置，按 x、y、z 排列，单位为米。
         * @param[in] offsets 单元连接的行边界，长度为单元数加一。
         * @param[in] connectivity 按布局局部顺序排列的零基输出点下标。
         * @param[in] layouts 与单元一一对应的固定节点数布局。
         * @param[in] pointIdentity 与输出点对齐的静态身份数组。
         * @param[in] cellIdentity 与输出单元对齐的静态身份数组。
         * @param[in] metadata 各自声明形状的全局元数据数组。
         *
         * @throws std::invalid_argument 网格结构、坐标、单元布局、数组内容或名称不符合约束。
         * @throws std::length_error 数值数组的载荷字节数无法表示。
         * @throws std::bad_alloc 校验期间分配临时存储失败。
         */
        VisualizationGrid(std::vector<std::array<double, 3>> points, std::vector<std::uint64_t> offsets,
                          std::vector<std::uint64_t> connectivity, std::vector<mesh::ElementType> layouts,
                          std::vector<NumericArray> pointIdentity, std::vector<NumericArray> cellIdentity,
                          std::vector<NumericArray> metadata);

        /*!
         * @brief 查询输出点数。
         * @return 坐标数组的长度。
         */
        std::size_t pointCount() const noexcept { return points_.size(); }

        /*!
         * @brief 查询输出单元数。
         * @return 单元布局数组的长度。
         */
        std::size_t cellCount() const noexcept { return layouts_.size(); }

        /*!
         * @brief 借用输出点坐标。
         * @return 按点编号排列的只读米制坐标视图。
         */
        std::span<const std::array<double, 3>> points() const noexcept { return points_; }

        /*!
         * @brief 借用单元连接的行边界。
         * @return 包含起始零和末端偏移的只读视图。
         */
        std::span<const std::uint64_t> offsets() const noexcept { return offsets_; }

        /*!
         * @brief 借用扁平单元连接。
         * @return 按单元及局部节点排列的只读点索引视图。
         */
        std::span<const std::uint64_t> connectivity() const noexcept { return connectivity_; }

        /*!
         * @brief 借用单元布局。
         * @return 按输出单元编号排列的只读布局视图。
         */
        std::span<const mesh::ElementType> layouts() const noexcept { return layouts_; }

        /*!
         * @brief 借用点身份数据。
         * @return 静态点数组的只读视图。
         */
        std::span<const NumericArray> pointIdentity() const noexcept { return pointIdentity_; }

        /*!
         * @brief 借用单元身份数据。
         * @return 静态单元数组的只读视图。
         */
        std::span<const NumericArray> cellIdentity() const noexcept { return cellIdentity_; }

        /*!
         * @brief 借用全局元数据。
         * @return 独立于点和单元元组数的只读数组视图。
         */
        std::span<const NumericArray> metadata() const noexcept { return metadata_; }

    private:
        std::vector<std::array<double, 3>> points_; //!< 米制输出点。
        std::vector<std::uint64_t> offsets_; //!< 长C+1的行边界。
        std::vector<std::uint64_t> connectivity_; //!< 输出点索引。
        std::vector<mesh::ElementType> layouts_; //!< 文件无关的单元布局。
        std::vector<NumericArray> pointIdentity_; //!< 节点静态标识。
        std::vector<NumericArray> cellIdentity_; //!< 单元静态标识。
        std::vector<NumericArray> metadata_; //!< 静态属性及分组CSR。
    };
} // namespace emberfield::field
