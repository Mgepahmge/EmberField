#include <Backend/Case/Temporal.cuh>
#include <Backend/Solver/Iterative/BiCgStab.cuh>
#include <Backend/Solver/Iterative/Pcg.cuh>
#include <Frontend/IO/Case/Case.cuh>
#include <Frontend/IO/Mesh/Msh.cuh>
#include <iostream>
#include <limits>
namespace {
    using namespace emberfield;


    void diagnostics(const problem::Diagnostics& d) {
        for (const auto& e : d.entries()) {
            std::cerr << e.code_ << ": " << e.message_ << '\n';
        }
    }


    std::unique_ptr<Solver<double, assembly::Index>> makeSolver(const problem::LinearOptions& o) {
        if (o.maxIterations_ > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::length_error("求解迭代上限超出int");
        }
        if (o.method_ == problem::LinearMethod::Cg) {
            PcgSolverOptions<double> options;
            options.maxIterations_ = static_cast<int>(o.maxIterations_);
            options.relativeTolerance_ = o.relativeTolerance_;
            options.absoluteTolerance_ = o.absoluteTolerance_;
            return std::make_unique<Pcg<double, assembly::Index>>(options);
        }
        BiCgStabSolverOptions<double> options;
        options.maxIterations_ = static_cast<int>(o.maxIterations_);
        options.relativeTolerance_ = o.relativeTolerance_;
        options.absoluteTolerance_ = o.absoluteTolerance_;
        return std::make_unique<BiCgStab<double, assembly::Index>>(
            options, std::make_unique<Identity<double, assembly::Index>>());
    }


    Vector<double> solve(const systems::LinearSystem& s, const problem::LinearOptions& o,
                         const Vector<double>* physical) {
        auto solver = makeSolver(o);
        solver->setup(s.matrix());
        Vector<double> x(s.rhs().size());
        if (physical && o.initialGuess_ == problem::InitialGuess::PreviousStep) {
            x.copyDataFrom(*physical);
        }
        else {
            const auto code = cudaMemset(x.deviceData(), 0, x.size() * sizeof(double));
            if (code != cudaSuccess) {
                throw CudaError(code, "cudaMemset initial guess");
            }
        }
        const auto report = solver->apply(s.rhs(), x);
        std::cout << "iterations=" << report.iterations_ << " residual=" << report.residualNorm_ << '\n';
        if (report.status_ != SolveStatus::Converged) {
            throw std::runtime_error("线性求解未收敛");
        }
        return x;
    }
} // namespace


int main(int argc, char** argv) {
    using namespace emberfield;
    if (argc != 2) {
        std::cerr << "用法: solve-case <case.json>\n";
        return 2;
    }
    try {
        auto input = io::loadCase(argv[1]);
        diagnostics(input.diagnostics_);
        if (!input.definition_) {
            return 2;
        }
        auto msh = io::loadMsh(input.definition_->mesh_.path_);
        auto binding = problem::bindCase(*input.definition_, std::make_shared<const mesh::Mesh>(std::move(msh.mesh_)));
        diagnostics(binding.diagnostics_);
        if (!binding.bound_) {
            return 2;
        }
        auto space = problem::buildTemperatureSpace(*binding.bound_);
        diagnostics(space.diagnostics_);
        if (!space.space_) {
            return 2;
        }
        auto prepared = problem::prepareThermalCase(binding.bound_, space.space_);
        diagnostics(prepared.diagnostics());
        if (!prepared.ok()) {
            return 2;
        }
        const auto& def = binding.bound_->data().definition_;
        const auto& spaceInfo = *space.space_;
        Vector<double> result;
        if (!def.time_) {
            const auto model = problem::assembleThermalModel(problem::buildThermalAssemblyPlan(prepared.prepared()));
            std::cout << "DOF=" << spaceInfo.dofCount() << " nnz=" << model.spatial().nonZeroCount() << '\n';
            result = solve(problem::buildThermalSteadySystem(model), def.linearSolver_, nullptr);
        }
        else {
            const auto plan = problem::buildThermalEvolutionPlan(prepared.prepared());
            problem::ThermalTimeCursor cursor(plan);
            problem::ThermalEvolutionContext evolution(plan);
            auto previousState = problem::evaluateThermalState(plan, def.time_->start_);
            const auto initial = evolution.assemble(previousState);
            std::cout << "DOF=" << spaceInfo.dofCount() << " nnz=" << initial.model().spatial().nonZeroCount() << '\n';
            result = Vector<double>(std::span<const double>(*prepared.prepared()->conditions()->initialTemperature()));
            const auto& constraints = prepared.prepared()->conditions()->constraints();
            while (const auto step = cursor.peek()) {
                const auto numeric = evolution.assemble(problem::evaluateThermalState(plan, step->end_));
                const auto system = problem::buildThermalStepSystem(numeric, result, previousState, *step);
                const auto candidate = solve(system, def.linearSolver_, &result);
                result =
                    systems::projectTemperatureState(candidate, constraints.dofs(), numeric.parameters().constraints());
                cursor.accept(*step);
                previousState = numeric.parameters();
                std::cout << "step=" << step->index_ << " time=" << step->end_ << " dt=" << step->duration_ << '\n';
            }
        }
        std::vector<double> temperatures(result.size());
        result.copyToHost(temperatures);
        const auto [minimum, maximum] = std::minmax_element(temperatures.begin(), temperatures.end());
        std::cout << "temperature[K]=[" << *minimum << ", " << *maximum << "]\n";
        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
