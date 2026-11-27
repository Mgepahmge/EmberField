/** @file Definition.cu @brief 算例预条件配置的稳定协议名称。 */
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
