/**
 * @file src/Core/Algorithms/Mesh/FacetTopology.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 不分配容器的侧枚举与确定性排序。
 *
 * @details 按计算步骤组织操作，并显式接收输入与可写工作区。
 */

/**
 * @namespace emberfield::algorithms::mesh
 * @brief 枚举并归并网格侧面，构造邻接关系。
 */

#include <Core/Algorithms/Mesh/FacetTopology.cuh>
#include <algorithm>
#include <stdexcept>

namespace emberfield::algorithms::mesh {
    namespace {
        struct SideLayout {
            std::array<std::array<Index, 4>, 6> nodes_{}; //!< 此单元的各侧节点编号。
            std::array<std::size_t, 6> sizes_{}; //!< 各局部侧的节点数。
            std::size_t count_{}; //!< 有效的局部侧数。
            SideLayout() = default;

            SideLayout(std::initializer_list<std::initializer_list<Index>> sides) {
                for (auto side : sides) {
                    sizes_[count_] = side.size();
                    std::copy(side.begin(), side.end(), nodes_[count_].begin());
                    ++count_;
                }
            }
        };

        SideLayout sideNodes(const ElementType& t) {
            if (t.order_ != 1 || t.referenceLayout_ != "complete") {
                return {};
            }
            if (t.family_ == CellFamily::Triangle && t.dimension_ == 2 && t.nodeCount_ == 3) {
                return SideLayout{{0, 1}, {1, 2}, {2, 0}};
            }
            if (t.family_ == CellFamily::Quadrilateral && t.dimension_ == 2 && t.nodeCount_ == 4) {
                return SideLayout{{0, 1}, {1, 2}, {2, 3}, {3, 0}};
            }
            if (t.family_ == CellFamily::Tetrahedron && t.dimension_ == 3 && t.nodeCount_ == 4) {
                return SideLayout{{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {2, 0, 3}};
            }
            if (t.family_ == CellFamily::Hexahedron && t.dimension_ == 3 && t.nodeCount_ == 8) {
                return SideLayout{{0, 3, 2, 1}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}, {4, 5, 6, 7}};
            }
            if (t.family_ == CellFamily::Prism && t.dimension_ == 3 && t.nodeCount_ == 6) {
                return SideLayout{{0, 2, 1}, {3, 4, 5}, {0, 1, 4, 3}, {1, 2, 5, 4}, {2, 0, 3, 5}};
            }
            if (t.family_ == CellFamily::Pyramid && t.dimension_ == 3 && t.nodeCount_ == 5) {
                return SideLayout{{0, 3, 2, 1}, {0, 1, 4}, {1, 2, 4}, {2, 3, 4}, {3, 0, 4}};
            }
            return {};
        }
    } // namespace

    FacetCounts countFacets(const Mesh& mesh, std::span<const CellRef> active, std::size_t limit) {
        if (!limit) {
            throw std::invalid_argument("侧访问限额必须为正");
        }
        FacetCounts counts;
        for (auto cell : active) {
            (void)mesh.connectivity(cell.block_, cell.element_);
            auto layout = sideNodes(mesh.data().elements_.at(cell.block_).type_);
            if (!layout.count_) {
                ++counts.unsupported_;
            }
            if (layout.count_ > limit - counts.visits_) {
                throw std::length_error("侧访问数超过限额");
            }
            counts.visits_ += layout.count_;
        }
        return counts;
    }

    bool sameFacet(const FacetRecord& a, const FacetRecord& b) {
        return a.size_ == b.size_ && std::equal(a.nodes_.begin(), a.nodes_.begin() + a.size_, b.nodes_.begin());
    }

    void enumerateFacets(const Mesh& mesh, std::span<const CellRef> active, std::span<FacetRecord> records,
                         std::span<CellRef> unsupported, std::span<CellRef> cells) {
        std::copy(active.begin(), active.end(), cells.begin());
        std::sort(cells.begin(), cells.end());
        if (std::adjacent_find(cells.begin(), cells.end()) != cells.end()) {
            throw std::invalid_argument("活动单元重复");
        }
        std::size_t cursor = 0, unknown = 0;
        for (auto cell : active) {
            auto nodes = mesh.connectivity(cell.block_, cell.element_);
            auto layout = sideNodes(mesh.data().elements_.at(cell.block_).type_);
            if (!layout.count_) {
                unsupported[unknown++] = cell;
            }
            for (std::size_t side = 0; side < layout.count_; ++side) {
                auto& record = records[cursor];
                record.size_ = layout.sizes_[side];
                record.use_ = {cell, side};
                record.ordinal_ = cursor;
                for (std::size_t i = 0; i < record.size_; ++i) {
                    record.nodes_[i] = nodes[layout.nodes_[side][i]];
                }
                std::sort(record.nodes_.begin(), record.nodes_.begin() + record.size_);
                ++cursor;
            }
        }
        std::sort(records.begin(), records.end(), [](const auto& a, const auto& b) {
            if (sameFacet(a, b)) {
                return a.ordinal_ < b.ordinal_;
            }
            return std::lexicographical_compare(a.nodes_.begin(), a.nodes_.begin() + a.size_, b.nodes_.begin(),
                                                b.nodes_.begin() + b.size_);
        });
    }

    void groupFacets(std::span<const FacetRecord> records, std::vector<emberfield::mesh::Facet>& facets) {
        using emberfield::mesh::Facet;
        for (std::size_t begin = 0; begin < records.size();) {
            std::size_t end = begin + 1;
            while (end < records.size() && sameFacet(records[begin], records[end])) {
                ++end;
            }
            Facet facet;
            const auto& first = records[begin];
            facet.nodes_.assign(first.nodes_.begin(), first.nodes_.begin() + first.size_);
            facet.uses_.reserve(end - begin);
            for (auto i = begin; i < end; ++i) {
                facet.uses_.push_back(records[i].use_);
            }
            facets.push_back(std::move(facet));
            begin = end;
        }
    }
} // namespace emberfield::algorithms::mesh
