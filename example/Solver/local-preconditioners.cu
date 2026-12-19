
#include <Backend/Solver/Iterative/BiCgStab.cuh>
#include <Backend/Solver/Iterative/Pcg.cuh>
#include <Backend/Solver/Preconditioner/BlockCholesky.cuh>
#include <Backend/Solver/Preconditioner/BlockSor.cuh>
#include <Backend/Solver/Preconditioner/BlockSsor.cuh>
#include <Backend/Solver/Preconditioner/Diagonal.cuh>
#include <Backend/Solver/Preconditioner/Fsai.cuh>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
namespace {
    using namespace emberfield;
    using Clock = std::chrono::steady_clock;


    double milliseconds(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }


    std::unique_ptr<Preconditioner<double>> make(const std::string& kind, std::size_t block) {
        if (kind == "identity") {
            return std::make_unique<Identity<double>>();
        }
        if (kind == "diagonal") {
            return std::make_unique<DiagonalPreconditioner<double>>();
        }
        if (kind == "fsai") {
            return std::make_unique<Fsai<double>>();
        }
        if (kind == "sor" || kind == "backwardSor") {
            BlockSorPreOptions<double> o;
            o.blockSize_ = block;
            o.backward_ = kind == "backwardSor";
            o.localSweeps_ = 2;
            return std::make_unique<BlockSor<double>>(std::move(o));
        }
        if (kind == "cholesky") {
            BlockCholeskyPreOptions o;
            o.blockSize_ = block;
            return std::make_unique<BlockCholesky<double>>(std::move(o));
        }
        BlockSsorPreOptions<double> o;
        o.blockSize_ = block;
        return std::make_unique<BlockSsor<double>>(std::move(o));
    }
} // namespace


int main(int argc, char** argv) {
    try {
        const int side = argc > 1 ? std::stoi(argv[1]) : 128, repeats = argc > 2 ? std::stoi(argv[2]) : 5;
        const int block = argc > 3 ? std::stoi(argv[3]) : 32;
        const double horizontal = argc > 4 ? std::stod(argv[4]) : 1.;
        if (side < 2 || side > 1024 || repeats < 1 || repeats > 100 || block < 1 || block > 128 ||
            !std::isfinite(horizontal) || horizontal <= 0) {
            throw std::invalid_argument("Invalid benchmark options");
        }
        const int n = side * side;
        std::vector<int> offsets{0}, columns;
        std::vector<double> entries, b(n), exact(n), zero(n), scales(n);
        for (int i = 0; i < n; ++i) {
            scales[i] = 1 + 3. * (i % 17) / 16.;
            exact[i] = std::sin(.013 * (i + 1)) + std::cos(.021 * (i / side + 1)) + .1 * std::sin(.31 * i);
        }
        for (int i = 0; i < n; ++i) {
            std::vector<std::pair<int, double>> row{{i, 2 * (horizontal + 1) * scales[i] * scales[i]}};
            for (int j : {i - side, i - 1, i + 1, i + side}) {
                if (j < 0 || j >= n || (std::abs(i - j) == 1 && i / side != j / side)) {
                    continue;
                }
                row.emplace_back(j, -(std::abs(i - j) == 1 ? horizontal : 1) * scales[i] * scales[j]);
            }
            std::sort(row.begin(), row.end());
            for (auto [j, value] : row) {
                columns.push_back(j);
                entries.push_back(value);
                b[i] += value * exact[j];
            }
            offsets.push_back(static_cast<int>(entries.size()));
        }
        CsrMatrix<double> a(n, n, offsets, columns, entries);
        Vector<double> rhs(b), x(zero), r(n);
        linalg::IterationContext<double> check(a);
        bool passed = true;
        std::cout << "side,rows,nnz,horizontal,block,kind,method,repeat,pc_setup_ms,apply_ms,solver_setup_ms,solve_ms,"
                     "iterations,relative_residual,max_error,converged\n"
                  << std::setprecision(12);
        for (const std::string kind : {"identity", "diagonal", "sor", "backwardSor", "ssor", "cholesky", "fsai"}) {
            for (int repeat = -1; repeat < repeats; ++repeat) {
                auto pc = make(kind, block);
                auto start = Clock::now();
                pc->setup(a);
                execution::check(cudaDeviceSynchronize(), "benchmark preconditioner setup");
                const double pcSetup = milliseconds(start);
                pc->apply(rhs, r);
                execution::check(cudaDeviceSynchronize(), "benchmark preconditioner warmup");
                start = Clock::now();
                for (int k = 0; k < 100; ++k) {
                    pc->apply(rhs, r);
                }
                execution::check(cudaDeviceSynchronize(), "benchmark preconditioner apply");
                const double apply = milliseconds(start) / 100.;
                const bool nonsymmetric = kind == "sor" || kind == "backwardSor";
                std::unique_ptr<Solver<double>> solver;
                if (nonsymmetric) {
                    BiCgStabSolverOptions<double> o;
                    o.relativeTolerance_ = 1e-8;
                    o.maxIterations_ = 10000;
                    solver = std::make_unique<BiCgStab<double>>(o, make(kind, block));
                }
                else {
                    PcgSolverOptions<double> o;
                    o.relativeTolerance_ = 1e-8;
                    o.maxIterations_ = 10000;
                    solver = std::make_unique<Pcg<double>>(o, make(kind, block));
                }
                start = Clock::now();
                solver->setup(a);
                execution::check(cudaDeviceSynchronize(), "benchmark solver setup");
                const double setup = milliseconds(start);
                x.copyFromHost(zero);
                execution::check(cudaDeviceSynchronize(), "benchmark initial guess");
                start = Clock::now();
                const auto result = solver->apply(rhs, x);
                execution::check(cudaDeviceSynchronize(), "benchmark solve");
                const double solve = milliseconds(start);
                check.residual(rhs, x, r);
                const double residual = check.norm(r) / check.norm(rhs);
                std::vector<double> actual(n);
                x.copyToHost(actual);
                double error = 0;
                for (int i = 0; i < n; ++i) {
                    error = std::max(error, std::abs(actual[i] - exact[i]));
                }
                const bool ok = result.status_ == SolveStatus::Converged && residual <= 1e-8 && error < 1e-3;
                passed &= ok;
                if (repeat >= 0) {
                    std::cout << side << ',' << n << ',' << entries.size() << ',' << horizontal << ',' << block << ','
                              << kind << ',' << (nonsymmetric ? "bicgstab" : "cg") << ',' << repeat << ',' << pcSetup
                              << ',' << apply << ',' << setup << ',' << solve << ',' << result.iterations_ << ','
                              << residual << ',' << error << ',' << ok << '\n'
                              << std::flush;
                }
            }
        }
        return passed ? 0 : 1;
    }
    catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
