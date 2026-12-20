/**
 * @file src/Core/DataStructure/Case/Definition.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 算例预条件配置的稳定协议名称。
 *
 * @details 提供可跨计算层使用的数据表示及资源约定。
 */
#include <Core/DataStructure/Case/Definition.cuh>
#include <stdexcept>

namespace emberfield::problem {
    std::string_view preconditionerName(PreconditionerKind kind) {
        switch (kind) {
        case PreconditionerKind::Identity:
            return "identity";
        case PreconditionerKind::Diagonal:
            return "diagonal";
        case PreconditionerKind::BlockSor:
            return "blockSor";
        case PreconditionerKind::BlockSsor:
            return "blockSsor";
        case PreconditionerKind::BlockCholesky:
            return "blockCholesky";
        }
        throw std::invalid_argument("Unknown preconditioner kind");
    }
} // namespace emberfield::problem
