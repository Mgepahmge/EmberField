/** @file local-preconditioners.cu @brief 在相同已知解系统上比较固定局部预条件动作。 */
#include <Backend/Solver/Iterative/BiCgStab.cuh>
#include <Backend/Solver/Iterative/Cg.cuh>
#include <Backend/Solver/Preconditioner/BlockRelaxation.cuh>
#include <Backend/Solver/Preconditioner/DiagonalPreconditioner.cuh>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
namespace {
    using namespace emberfield;
    using Clock = std::chrono::steady_clock;
    /** @brief 测量同步操作墙钟毫秒。@param start 起点。@pre 单调时钟。@return 毫秒。
     * @code auto t=milliseconds(start); @endcode */
    double milliseconds(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    /** @brief 选择独立预条件对象。@param kind 名字。@param block 固定块行数。@pre 名字合法。
     * @return 独占对象。@code auto p=make("ssor",32); @endcode */
    std::unique_ptr<Preconditioner<double>> make(const std::string& kind, std::size_t block) {
        if (kind == "identity") {
            return std::make_unique<Identity<double>>();
        }
        if (kind == "diagonal") {
            return std::make_unique<DiagonalPreconditioner<double>>();
        }
        BlockRelaxationOptions<double> o;
        o.blockSize_ = block;
        if (kind == "sor" || kind == "backwardSor") {
            o.method_ = kind == "sor" ? LocalRelaxation::ForwardSor : LocalRelaxation::BackwardSor;
            o.localSweeps_ = 2;
        }
        else if (kind == "cholesky") {
            o.method_ = LocalRelaxation::Cholesky;
        }
        return std::make_unique<BlockRelaxation<double>>(o);
    }
} // namespace
/** @brief 运行一次预热和多次正式测量，输出逐次CSV，不预先承诺任何动作更快。
 * @param argc 参数数量。@param argv 边长、重复数、块大小、水平耦合权重。
 * @pre CUDA可用；边长2..1024，重复数1..100，块大小1..128，正有限权重。
 * @return 全部真实残差与解误差达标为零；错误为一。
 * @code ./local-preconditioners 128 5 32 1 @endcode */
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
        for (const std::string kind : {"identity", "diagonal", "sor", "backwardSor", "ssor", "cholesky"}) {
            for (int repeat = -1; repeat < repeats; ++repeat) {
                auto pc = make(kind, block);
                auto start = Clock::now();
                pc->setup(a);
                const double pcSetup = milliseconds(start);
                pc->apply(rhs, r);
                start = Clock::now();
                for (int k = 0; k < 100; ++k) {
                    pc->apply(rhs, r);
                }
                const double apply = milliseconds(start) / 100.;
                const bool nonsymmetric = kind == "sor" || kind == "backwardSor";
                std::unique_ptr<Solver<double>> solver;
                if (nonsymmetric) {
                    BiCgStabOptions<double> o;
                    o.relativeTolerance_ = 1e-8;
                    o.maxIterations_ = 10000;
                    solver = std::make_unique<BiCgStab<double>>(o, make(kind, block));
                }
                else {
                    CgOptions<double> o;
                    o.relativeTolerance_ = 1e-8;
                    o.maxIterations_ = 10000;
                    solver = std::make_unique<Cg<double>>(o, make(kind, block));
                }
                start = Clock::now();
                solver->setup(a);
                const double setup = milliseconds(start);
                x.copyFromHost(zero);
                start = Clock::now();
                const auto result = solver->apply(rhs, x);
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
