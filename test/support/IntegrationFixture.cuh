#pragma once
#include <Backend/FEM/Element/Integration.cuh>

namespace integrationfixture {


    inline emberfield::mesh::MeshData data(unsigned d = 2) {
        using namespace emberfield::mesh;
        MeshData m;
        m.nodes_ = {{91, {0, 0, 0}, {}, {}}, {37, {1, 0, 0}, {}, {}}, {10000000001ULL, {0, 1, 0}, {}, {}}};
        if (d == 3) {
            m.nodes_.push_back({15, {0, 0, 1}, {}, {}});
        }
        ElementBlock block;
        block.type_ = {d == 2 ? CellFamily::Triangle : CellFamily::Tetrahedron, static_cast<int>(d), d + 1, 1,
                       "complete"};
        block.tags_ = {200};
        block.offsets_ = {0, d + 1};
        for (std::size_t i = 0; i < d + 1; ++i) {
            block.nodes_.push_back(i);
        }
        m.elements_.push_back(block);
        return m;
    }


    inline std::shared_ptr<const emberfield::fem::FiniteElementSpace> space(emberfield::mesh::MeshData m = data()) {
        using namespace emberfield;
        std::vector<mesh::CellRef> cells;
        std::vector<fem::ElementKey> keys;
        for (std::size_t b = 0; b < m.elements_.size(); ++b) {
            for (std::size_t e = 0; e < m.elements_[b].tags_.size(); ++e) {
                cells.push_back({b, e});
                keys.push_back({m.elements_[b].type_.family_});
            }
        }
        auto r = fem::buildFiniteElementSpace(std::make_shared<const mesh::Mesh>(std::move(m)), cells, keys);
        if (!r.space_) {
            throw std::logic_error("无效空间测试夹具");
        }
        return r.space_;
    }


    inline std::shared_ptr<const emberfield::fem::PreparedGeometry> geometry(emberfield::mesh::MeshData m = data(),
                                                                             emberfield::fem::GeometryOptions o = {}) {
        return emberfield::fem::buildPreparedGeometry(space(std::move(m)), o);
    }
} // namespace integrationfixture
