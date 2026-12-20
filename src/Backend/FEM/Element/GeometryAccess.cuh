/**
 * @file src/Backend/FEM/Element/GeometryAccess.cuh
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 接管经过校验的仿射几何结果。
 *
 * @details 内部工厂把 Core 生成的几何数据存入 Backend
 * 只读对象，连接空间、母元和侧的来源。封装类控制这些候选状态的构造权限。
 */
#pragma once
#include <Backend/FEM/Element/Geometry.cuh>

/**
 * @brief 受限几何构造与共享拓扑访问。 */
namespace emberfield::fem::detail {
    /**
     * @class emberfield::fem::detail::GeometryAccess
     * @brief 公开工厂与同源热准备链的受限构造访问。
     * @code{.cpp}
     * auto g = GeometryAccess::build(s, o, n, u, topology);
     * @endcode
     */
    class GeometryAccess {
    public:
        /*!
         * @brief 准备数值几何，共享拓扑或自行建立。
         * @param[in] space 空间。
         * @param[in] options 几何选项。
         * @param[in] maxCells 单元限额。
         * @param[in] maxFacetUses 侧use限额。
         * @param[in] topology 内部已认证同网格同序活动单元的拓扑，空表示自行构建。
         * @pre 非空topology只能来自封闭绑定链，来源由调用层context验证，且无外部可变别名。
         * @return 完整只读几何；保留全部几何与邻接检查。
         * @code{.cpp}
         * auto g = GeometryAccess::build(s, o, n, u, topology);
         * @endcode
         */
        static std::shared_ptr<const PreparedGeometry> build(std::shared_ptr<const FiniteElementSpace> space,
                                                             const GeometryOptions& options, std::size_t maxCells,
                                                             std::size_t maxFacetUses,
                                                             std::shared_ptr<const mesh::FacetTopology> topology);
    };
} // namespace emberfield::fem::detail
