#pragma once
#include <Frontend/IO/Matrix/MatrixMarket.cuh>
#include <array>
#include <cstdint>

namespace emberfield::testoracle {


    struct StrengthGraph {
        io::HostCsr edges_;
    };


    struct AggregateMap {
        std::vector<int> fineToCoarse_;
        std::vector<int> offsets_;
        std::vector<int> members_;
        std::array<std::size_t, 4> histogram_{};


        int coarseRows() const noexcept { return offsets_.empty() ? 0 : static_cast<int>(offsets_.size() - 1); }
    };


    io::HostCsr canonicalMatrix(const io::HostCsr& matrix);


    StrengthGraph strengthGraph(const io::HostCsr& matrix, double threshold);


    std::vector<int> matchPairs(const StrengthGraph& graph, int rounds);


    StrengthGraph contractGraph(const StrengthGraph& graph, const std::vector<int>& map);


    AggregateMap aggregate(const StrengthGraph& graph, int rounds, bool absorbSingletons);


    io::HostCsr aggregateGalerkin(const io::HostCsr& matrix, const AggregateMap& transfer);
} // namespace emberfield::testoracle
