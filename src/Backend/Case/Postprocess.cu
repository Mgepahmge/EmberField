/**
 * @file src/Backend/Case/Postprocess.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 复用有限元几何建立身份映射、AABB定位以及GPU物理场和离散热量诊断。
 *
 * @details 用于内存算例流程，与文件解析及结果发布解耦。
 */
#include <Backend/Case/Postprocess.cuh>
#include <Backend/Case/Region.cuh>
#include <Backend/Case/System.cuh>
#include <Backend/Case/Temporal.cuh>
#include <Backend/Solver/LinearAlgebra/IterationContext.cuh>
#include <Backend/Thermal/PostprocessOperations.cuh>
#include <Core/Algorithms/FEM/SimplexLocation.cuh>
#include <Core/Algorithms/Thermal/Balances.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include "ThermalSampling.cuh"

namespace emberfield::problem {
    namespace {
        using Point = std::array<double, 3>;

        /*!
         * @brief 受检预算乘法。
         * @param[in] a 数量。
         * @param[in] b 大小。
         * @pre 无。
         * @return 字节；超限length_error。
         * @code
         * auto
         * n=bytes(c,64);
         * @endcode
         */
        std::size_t bytes(std::size_t a, std::size_t b) {
            if (b && a > SIZE_MAX / b) {
                throw std::length_error("后处理预算溢出");
            }
            return a * b;
        }

        /**
         * @brief 已定位的监测，不在每步搜索。
         * @code
         * Resolved r;
         * @endcode
         */
        struct Resolved {
            std::vector<std::size_t> rows_; //!< 区域活动行。
            std::vector<std::uint64_t> dofs_; //!< 插值DOF。
            std::vector<double> weights_; //!< 插值权重。
            MonitorLocation location_; //!< 类型化有效定位，不含文件格式。
        };
    } // namespace

    /**
     * @struct ThermalPostprocessPlan::Impl
     * @brief 保存同源后处理网格、采样定位与设备工作区。
     */
    struct ThermalPostprocessPlan::Impl {
        std::shared_ptr<const PreparedThermalCase> prepared_; //!< 同源准备。
        std::shared_ptr<const field::VisualizationGrid> grid_; //!< 静态可视化网格。
        std::vector<thermal::P1CellSample> cells_; //!< 单元GPU批上传源。
        std::unique_ptr<thermal::detail::P1PostprocessWorkspace> cellWorkspace_; //!< 借用cells_的有界设备链。
        std::optional<AssembledThermalModel> spatialOwner_; //!< 保留不可变S身份，防止地址复用。
        std::optional<AssembledThermalModel> capacityOwner_; //!< 保留固定M身份。
        std::unique_ptr<linalg::IterationContext<double, assembly::Index>> spatialOperation_, //!< 空间矩阵乘法计划。
            capacityOperation_; //!< 热容矩阵乘法计划。

        /*!
         * @brief 对不可变模型矩阵复用执行计划。
         * @param[in] model 同源模型。
         * @param[in] x 向量。
         * @param[in] capacity 是否使用M。
         * @pre 模型来自封闭组装链。
         * @return 新独立设备结果。
         * @code
         * auto value=s.product(model,t,true);
         * @endcode
         */
        auto operations(const AssembledThermalModel& model, bool capacity) {
            auto& owner = capacity ? capacityOwner_ : spatialOwner_;
            auto& operation = capacity ? capacityOperation_ : spatialOperation_;
            const auto& matrix = capacity ? *model.capacity() : model.spatial();
            const bool same = owner &&
                (capacity ? owner->capacity()->deviceValues() : owner->spatial().deviceValues()) ==
                    matrix.deviceValues();
            if (!same) {
                auto candidate = std::make_unique<linalg::IterationContext<double, assembly::Index>>(matrix);
                owner = model;
                operation = std::move(candidate);
            }
            return operation->operations();
        }

        std::vector<thermal::BoundaryPowerSample> boundary_; //!< 已积分自然功率项。
        std::vector<thermal::BoundaryPowerSample> boundaryUnits_; //!< 单位h迹积分，通量使用面积。
        std::vector<double> boundaryAreas_; //!< 自然侧面积乘二维厚度。
        std::vector<std::size_t> boundaryDefinitions_; //!< 功率项定义行。
        std::vector<Resolved> monitors_; //!< 静态定位。
        double sourcePower_{}; //!< 体源积分总功率。
        bool requiresTime_{}; //!< 物理定义含时变表达式，禁止省略快照。

        /*!
         * @brief 校验快照并借用对应约束。
         * @param[in] state 当前参数或空。
         * @pre 同源。
         * @return g数组。
         * @code
         * auto& g=s.constraints(state);
         * @endcode
         */
        const std::vector<double>& constraints(const EvaluatedThermalState* state) const {
            if (state) {
                if (!state->plan() || state->plan()->assemblyPlan()->prepared() != prepared_) {
                    throw std::invalid_argument("后处理时间快照来源错配");
                }
                return state->constraints();
            }
            if (requiresTime_) {
                throw std::invalid_argument("时变后处理必须提供参数快照");
            }
            return prepared_->conditions()->constraints().temperatures();
        }
    };

    ThermalPostprocessPlan::ThermalPostprocessPlan(std::shared_ptr<const PreparedThermalCase> prepared) :
        impl_(std::make_unique<Impl>()) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::problem::ThermalPostprocessPlan::ThermalPostprocessPlan",
                                    emberfield::NvtxColor::Yellow);
        if (!prepared) {
            throw std::invalid_argument("后处理准备对象为空");
        }
        auto& s = *impl_;
        s.prepared_ = std::move(prepared);
        const auto& p = *s.prepared_;
        const auto& space = *p.space();
        const auto& d = p.bound()->data();
        const auto& def = d.definition_;
        const auto& m = d.mesh_->data();
        const auto& limits = def.output_.limits_;
        const auto count = space.cells().size(), points = space.dofCount();
        if (count > limits.maxCells_ || points > limits.maxPoints_ || bytes(count, 1400) > limits.maxHostBytes_ ||
            bytes(points, 192) > limits.maxHostBytes_ - bytes(count, 1400)) {
            throw std::length_error("后处理主机预算不足");
        }
        const auto baseBytes = bytes(count, 1400) + bytes(points, 192);
        if (bytes(p.conditions()->naturalTerms().size(),
                  2 * sizeof(thermal::BoundaryPowerSample) + sizeof(double) + sizeof(std::size_t)) >
            limits.maxHostBytes_ - baseBytes) {
            throw std::length_error("后处理自然边界缓存超过主机预算");
        }
        const auto batch = std::min(count, limits.batchCells_);
        const auto nnz = bytes(count, 16); // P1局部条目上界，仅预算估计，不创建矩阵。
        if (bytes(batch, 1024) > limits.maxDeviceBytes_ ||
            bytes(points, 128) > limits.maxDeviceBytes_ - bytes(batch, 1024) ||
            bytes(nnz, 64) > limits.maxDeviceBytes_ - bytes(batch, 1024) - bytes(points, 128)) {
            throw std::length_error("后处理设备预算不足");
        }
        const auto membership = buildPhysicalMembership(*d.mesh_, std::max<std::size_t>(1, limits.maxHostBytes_ / 256));
        std::vector<Point> xyz(points);
        std::vector<std::uint64_t> tags(points), dofs(points), offsets{0}, connectivity, cellTags, cellRows, materials,
            groupOffsets{0};
        std::vector<std::uint8_t> hasEntity, entityDimensions, groupDimensions;
        std::vector<std::int64_t> entities, groupTags;
        std::vector<mesh::ElementType> layouts;
        for (std::size_t i = 0; i < points; ++i) {
            const auto node = *space.dofInfo(i).node_;
            xyz[i] = p.bound()->position(node);
            if (space.dimension() == 2) {
                xyz[i][2] = 0;
            }
            tags[i] = m.nodes_[node].tag_;
            dofs[i] = i;
        }
        std::map<mesh::CellRef, std::vector<GroupKey>> groups;
        for (const auto& [key, members] : membership.members_) {
            for (auto ref : members) {
                groups[ref].push_back(key);
            }
        }
        const double scale = def.analysis_.thickness_.value_or(1);
        s.cells_.reserve(count);
        for (std::size_t row = 0; row < count; ++row) {
            const auto ref = space.cells()[row];
            const auto& block = m.elements_[ref.block_];
            const auto indices = space.cellDofs(row);
            const auto& geometry = p.geometry()->cells()[row];
            auto table = fem::evaluateCellIntegration(p.geometry(), row, 1);
            thermal::P1CellSample sample{};
            sample.dimension_ = space.dimension();
            sample.volume_ = geometry.measure() * scale;
            for (std::size_t a = 0; a < indices.size(); ++a) {
                sample.dofs_[a] = indices[a];
                connectivity.push_back(indices[a]);
                for (unsigned k = 0; k < sample.dimension_; ++k) {
                    sample.gradients_[a * 3 + k] = table.gradients()[a * sample.dimension_ + k];
                }
            }
            const auto material = p.conditions()->materialIndices()[row];
            const auto& mat = def.materials_[material];
            if (!p.needsPicard()) {
                sample.conductivity_ = detail::requireMaterialConstant(mat.conductivity_);
                if (def.time_) {
                    sample.capacity_ = detail::thermalCapacity(mat, ref);
                }
            }
            const auto& sourceOffsets = p.conditions()->sourceOffsets();
            const auto sourceRows = std::span<const std::size_t>(p.conditions()->sourceIndices())
                                        .subspan(sourceOffsets[row], sourceOffsets[row + 1] - sourceOffsets[row]);
            for (const auto index : sourceRows) {
                s.requiresTime_ |= !scalarConstant(def.sources_[index].value_);
            }
            sample.source_ =
                algorithms::thermal::sampleCellSource(def.sources_, sourceRows, def.time_ ? def.time_->start_ : 0);
            s.cells_.push_back(sample);
            offsets.push_back(connectivity.size());
            layouts.push_back(block.type_);
            cellTags.push_back(block.tags_[ref.element_]);
            cellRows.push_back(row);
            materials.push_back(material);
            hasEntity.push_back(block.classification_.has_value());
            entityDimensions.push_back(block.classification_ ? block.classification_->dimension_ : 0);
            entities.push_back(block.classification_ ? block.classification_->tag_ : 0);
            for (const auto& key : groups[ref]) {
                groupDimensions.push_back(key.first);
                groupTags.push_back(key.second);
            }
            groupOffsets.push_back(groupTags.size());
        }
        s.sourcePower_ = algorithms::thermal::sourcePower(s.cells_);
        using field::NumericArray;
        std::vector<NumericArray> pi, ci, metadata;
        pi.push_back({"sourceNodeTag", 1, points, "1", std::move(tags)});
        pi.push_back({"dofIndex", 1, points, "1", std::move(dofs)});
        ci.push_back({"sourceCellTag", 1, count, "1", std::move(cellTags)});
        ci.push_back({"sourceCellRow", 1, count, "1", std::move(cellRows)});
        ci.push_back({"materialIndex", 1, count, "1", std::move(materials)});
        ci.push_back({"hasEntity", 1, count, "1", std::move(hasEntity)});
        ci.push_back({"entityDimension", 1, count, "1", std::move(entityDimensions)});
        ci.push_back({"entityTag", 1, count, "1", std::move(entities)});
        metadata.push_back({"emberfieldSchemaVersion", 1, 1, "1", std::vector<std::uint32_t>{1}});
        metadata.push_back(
            {"dimension", 1, 1, "1", std::vector<std::uint8_t>{static_cast<std::uint8_t>(space.dimension())}});
        metadata.push_back({"coordinateScale", 1, 1, "1", std::vector<double>{def.coordinateScale_}});
        if (space.dimension() == 2) {
            metadata.push_back({"thickness", 1, 1, "m", std::vector<double>{scale}});
        }
        metadata.push_back({"physicalGroupOffsets", 1, groupOffsets.size(), "1", std::move(groupOffsets)});
        metadata.push_back({"physicalGroupDimensions", 1, groupDimensions.size(), "1", std::move(groupDimensions)});
        metadata.push_back({"physicalGroupTags", 1, groupTags.size(), "1", std::move(groupTags)});
        s.grid_ = std::make_shared<const field::VisualizationGrid>(std::move(xyz), std::move(offsets),
                                                                   std::move(connectivity), std::move(layouts),
                                                                   std::move(pi), std::move(ci), std::move(metadata));
        for (const auto& term : p.conditions()->naturalTerms()) {
            const auto table = fem::evaluateFacetIntegration(p.geometry(), term.facetIndex(), 2);
            const auto& boundary = def.boundaries_[term.definitionIndex()];
            if (const auto* flux = std::get_if<FluxBoundary>(&boundary.value_)) {
                s.requiresTime_ |= !scalarConstant(flux->flux_);
            }
            else {
                const auto& convection = std::get<ConvectionBoundary>(boundary.value_);
                s.requiresTime_ |=
                    !scalarConstant(convection.coefficient_) || !scalarConstant(convection.ambientTemperature_);
            }
            const auto sample = algorithms::thermal::integrateBoundaryPowerSample(
                term.globalDofs(), table.physicalWeights(), table.traceValues(), scale, boundary,
                def.time_ ? def.time_->start_ : 0);
            s.boundary_.push_back(sample.fixed_);
            s.boundaryUnits_.push_back(sample.unit_);
            s.boundaryAreas_.push_back(sample.area_);
            s.boundaryDefinitions_.push_back(term.definitionIndex());
        }
        for (const auto& boundary : def.boundaries_) {
            if (const auto* g = std::get_if<TemperatureBoundary>(&boundary.value_)) {
                s.requiresTime_ |= !scalarConstant(g->temperature_);
            }
        }
        std::vector<algorithms::fem::SimplexVertices> vertices;
        std::vector<std::size_t> order;
        std::vector<algorithms::fem::SimplexBox> boxes;
        if (std::any_of(def.output_.monitors_.begin(), def.output_.monitors_.end(),
                        [](const MonitorDefinition& x) { return std::holds_alternative<PointMonitor>(x.value_); })) {
            vertices.reserve(count);
            for (const auto& cell : p.geometry()->cells()) {
                vertices.emplace_back(cell.vertices());
            }
            order.resize(count);
            std::iota(order.begin(), order.end(), 0);
            boxes.reserve(count * 2);
            algorithms::fem::buildSimplexTree(vertices, order, boxes, 0, count);
        }
        std::size_t monitorBytes = 0;
        for (const auto& monitor : def.output_.monitors_) {
            Resolved r;
            r.location_.id_ = monitor.id_;
            if (const auto* n = std::get_if<NodeMonitor>(&monitor.value_)) {
                std::optional<std::uint64_t> found;
                for (std::size_t i = 0; i < points; ++i) {
                    if (m.nodes_[*space.dofInfo(i).node_].tag_ == n->nodeTag_) {
                        found = i;
                        break;
                    }
                }
                if (!found) {
                    throw std::invalid_argument("监测节点不在活动域: " + monitor.id_);
                }
                r.dofs_ = {*found};
                r.weights_ = {1};
                r.location_.value_ = ResolvedNode{n->nodeTag_, *found};
            }
            else if (const auto* point = std::get_if<PointMonitor>(&monitor.value_)) {
                std::size_t row = SIZE_MAX;
                std::array<double, 4> weights{};
                const double effectiveTolerance =
                    algorithms::fem::simplexLocationTolerance(point->positionM_, point->toleranceM_);
                algorithms::fem::locateSimplex(vertices, order, boxes, 0, point->positionM_, effectiveTolerance, row,
                                               weights);
                if (row == SIZE_MAX) {
                    throw std::invalid_argument("监测点不在活动域闭包内: " + monitor.id_);
                }
                const auto indices = space.cellDofs(row);
                r.dofs_.assign(indices.begin(), indices.end());
                r.weights_.assign(weights.begin(), weights.begin() + indices.size());
                const auto actual = algorithms::fem::interpolateSimplexPoint(vertices[row], weights);
                r.location_.value_ = ResolvedPoint{row, r.weights_, actual, effectiveTolerance};
            }
            else {
                const auto& region = std::get<RegionMonitor>(monitor.value_);
                auto selected = resolveRegion(region.region_, membership);
                if (selected.diagnostics_.hasErrors()) {
                    throw std::invalid_argument("区域监测选择失败: " + monitor.id_);
                }
                const double volume =
                    algorithms::thermal::selectRegionCells(space.cells(), selected.cells_, s.cells_, r.rows_);
                if (r.rows_.empty()) {
                    throw std::invalid_argument("区域监测活动交集为空: " + monitor.id_);
                }
                r.location_.value_ = ResolvedRegion{r.rows_.size(), volume};
            }
            const auto additional = bytes(r.rows_.size() + r.dofs_.size() + r.weights_.size() + 64, 32);
            const auto base = bytes(count, 1400) + bytes(points, 192) +
                bytes(p.conditions()->naturalTerms().size(),
                      2 * sizeof(thermal::BoundaryPowerSample) + sizeof(double) + sizeof(std::size_t));
            if (additional > limits.maxHostBytes_ - base - monitorBytes) {
                throw std::length_error("监测定位缓存超出主机预算");
            }
            monitorBytes += additional;
            s.monitors_.push_back(std::move(r));
        }
        const auto estimated = bytes(batch, 1024) + bytes(points, 128) + bytes(nnz, 64);
        const auto cacheBudget = std::min<std::size_t>(192ULL * 1024 * 1024, limits.maxDeviceBytes_ - estimated);
        s.cellWorkspace_ = std::make_unique<thermal::detail::P1PostprocessWorkspace>(
            s.cells_, std::max<std::size_t>(1, batch), cacheBudget);
    }

    ThermalPostprocessPlan::~ThermalPostprocessPlan() noexcept = default;
    ThermalPostprocessPlan::ThermalPostprocessPlan(ThermalPostprocessPlan&&) noexcept = default;
    ThermalPostprocessPlan& ThermalPostprocessPlan::operator=(ThermalPostprocessPlan&&) noexcept = default;

    const std::shared_ptr<const field::VisualizationGrid>& ThermalPostprocessPlan::grid() const noexcept {
        return impl_->grid_;
    }

    std::vector<MonitorLocation> ThermalPostprocessPlan::monitorLocations() const {
        std::vector<MonitorLocation> result;
        result.reserve(impl_->monitors_.size());
        for (const auto& monitor : impl_->monitors_) {
            result.push_back(monitor.location_);
        }
        return result;
    }

    field::FieldSnapshot ThermalPostprocessPlan::evaluateThermalFields(const Vector<double>& temperature,
                                                                       std::uint64_t step, std::optional<double> time,
                                                                       bool initial,
                                                                       const EvaluatedThermalState* state) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::problem::ThermalPostprocessPlan::evaluateThermalFields",
                                    emberfield::NvtxColor::Yellow);
        auto& s = *impl_;
        const auto& def = s.prepared_->bound()->data().definition_;
        const auto& output = def.output_;
        systems::validateTemperatureState(temperature, s.prepared_->conditions()->constraints().dofs(),
                                          s.constraints(state));
        if (state && (!time || *time != state->time())) {
            throw std::invalid_argument("后处理场时间错配");
        }
        const auto n = s.cells_.size();
        if (temperature.size() != s.grid_->pointCount() || def.time_.has_value() != time.has_value() ||
            (time && !std::isfinite(*time)) || (initial && (!def.time_ || step != 0))) {
            throw std::invalid_argument("结果场身份或维度不符");
        }
        std::vector<double> host(temperature.size());
        temperature.copyToHost(host);
        std::vector<thermal::P1CellValue> values(output.fields_.size() > 1 ? n : 0);
        for (std::size_t first = 0; output.fields_.size() > 1 && first < n;) {
            const auto count = std::min(output.limits_.batchCells_, n - first);
            auto batch = s.cellWorkspace_->fields(first, count, temperature);
            for (std::size_t i = 0; i < count; ++i) {
                values[first + i] = batch[i];
            }
            first += count;
        }
        std::vector<field::NumericArray> pointFields{{"temperature", 1, host.size(), "K", std::move(host)}}, cellFields;
        for (const auto field : output.fields_) {
            const auto f = std::string(outputFieldName(field));
            if (f != "temperature") {
                std::vector<double> v;
                v.reserve(n * 3);
                for (const auto& x : values) {
                    const auto* a = f == "heatFlux" ? x.flux_ : x.gradient_;
                    v.insert(v.end(), a, a + 3);
                }
                cellFields.push_back({f, 3, n, f == "heatFlux" ? "W/m^2" : "K/m", std::move(v)});
            }
        }
        return field::FieldSnapshot(s.grid_, step, time,
                                    initial ? field::SampleKind::Initial : field::SampleKind::Accepted,
                                    std::move(pointFields), std::move(cellFields));
    }

    std::vector<MonitorValue> ThermalPostprocessPlan::evaluateMonitors(const Vector<double>& temperature,
                                                                       const EvaluatedThermalState* state) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::problem::ThermalPostprocessPlan::evaluateMonitors",
                                    emberfield::NvtxColor::Yellow);
        auto& s = *impl_;
        const auto& def = s.prepared_->bound()->data().definition_;
        const auto& output = def.output_;
        systems::validateTemperatureState(temperature, s.prepared_->conditions()->constraints().dofs(),
                                          s.constraints(state));
        if (temperature.size() != s.grid_->pointCount()) {
            throw std::invalid_argument("监测温度维度不符");
        }
        std::vector<MonitorValue> result;
        std::vector<thermal::TemperatureSample> samples;
        for (const auto& r : s.monitors_) {
            if (!r.dofs_.empty()) {
                thermal::TemperatureSample sample{};
                sample.count_ = r.dofs_.size();
                for (unsigned a = 0; a < sample.count_; ++a) {
                    sample.dofs_[a] = r.dofs_[a];
                    sample.weights_[a] = r.weights_[a];
                }
                samples.push_back(sample);
            }
        }
        auto temperatures = thermal::interpolateTemperature(samples, temperature);
        std::size_t sampleIndex = 0;
        for (std::size_t i = 0; i < output.monitors_.size(); ++i) {
            const auto& monitor = output.monitors_[i];
            const auto& r = s.monitors_[i];
            if (!r.dofs_.empty()) {
                double t = temperatures[sampleIndex++];
                result.push_back({monitor.id_, std::holds_alternative<NodeMonitor>(monitor.value_) ? "node" : "point",
                                  "temperature", "K", t});
            }
            else {
                const auto& region = std::get<RegionMonitor>(monitor.value_);
                const auto stats = algorithms::thermal::reduceSelectedRegion(s.cells_, r.rows_, temperature,
                                                                             output.limits_.batchCells_);
                for (const auto statistic : region.statistics_) {
                    const auto f = std::string(regionStatisticName(statistic));
                    result.push_back({monitor.id_, "region", f, f == "storedEnergy" ? "J" : "K",
                                      algorithms::thermal::regionStatisticValue(stats, statistic)});
                }
            }
        }
        for (const auto& r : result) {
            if (!std::isfinite(r.value_)) {
                throw std::overflow_error("监测结果非有限");
            }
        }
        return result;
    }

    HeatBalanceReport ThermalPostprocessPlan::evaluateHeatBalance(const AssembledThermalModel& model,
                                                                  const Vector<double>& temperature,
                                                                  const Vector<double>* previous,
                                                                  std::optional<double> dt, bool initial,
                                                                  const EvaluatedThermalState* state,
                                                                  const EvaluatedThermalState* previousState) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::problem::ThermalPostprocessPlan::evaluateHeatBalance",
                                    emberfield::NvtxColor::Yellow);
        if (model.parameters().get() != state) {
            throw std::invalid_argument("后处理模型与参数快照身份错配");
        }
        auto& s = *impl_;
        if (s.prepared_->needsPicard()) {
            HeatBalanceReport unavailable;
            if (s.prepared_->bound()->data().definition_.output_.energy_.enabled_) {
                unavailable.status_ = "unavailable";
            }
            return unavailable;
        }
        const auto& def = s.prepared_->bound()->data().definition_;
        const auto& output = def.output_;
        systems::validateTemperatureState(temperature, s.prepared_->conditions()->constraints().dofs(),
                                          s.constraints(state));
        if (temperature.size() != s.grid_->pointCount() || (previous && previous->size() != temperature.size()) ||
            model.plan()->prepared().get() != s.prepared_.get() ||
            (def.time_ && !initial && (!previous || !dt || !std::isfinite(*dt) || *dt <= 0)) ||
            ((!def.time_ || initial) && (previous || dt))) {
            throw std::invalid_argument("热平衡模型或前态不相容");
        }
        if (previous) {
            systems::validateTemperatureState(*previous, s.prepared_->conditions()->constraints().dofs(),
                                              s.constraints(previousState));
            if (state &&
                (!previousState || previousState->plan() != state->plan() || state->time() <= previousState->time() ||
                 *dt != state->time() - previousState->time())) {
                throw std::invalid_argument("后处理历史时间错配");
            }
        }
        HeatBalanceReport result;
        if (output.energy_.enabled_) {
            auto& e = result;
            e.status_ = "unavailable";
            std::optional<algorithms::thermal::HeatBalanceOperations> spatial, capacity;
            if (model.capacity()) {
                capacity.emplace(s.operations(model, true));
            }
            if (!initial) {
                spatial.emplace(s.operations(model, false));
            }
            const auto& constraints = s.prepared_->conditions()->constraints().dofs();
            algorithms::thermal::evaluateDiscretePower(spatial ? &*spatial : nullptr, capacity ? &*capacity : nullptr,
                                                       temperature, model.load(), previous, dt, initial, constraints,
                                                       e);
            e.sourcePowerW_ = s.sourcePower_;
            if (state) {
                const auto& c = *s.prepared_->conditions();
                e.sourcePowerW_ =
                    algorithms::thermal::sourcePower(s.cells_, c.sourceOffsets(), c.sourceIndices(), state->sources());
            }
            const auto primary = state ? std::span<const double>(state->primary()) : std::span<const double>{};
            const auto ambient = state ? std::span<const double>(state->ambient()) : std::span<const double>{};
            auto powers = algorithms::thermal::boundaryPowers(def.boundaries_, s.boundary_, s.boundaryUnits_,
                                                              s.boundaryDefinitions_, s.boundaryAreas_, primary,
                                                              ambient, temperature, output.limits_.batchCells_);
            algorithms::thermal::completeHeatBalance(def.boundaries_, powers, output.energy_, initial, e);
        }
        return result;
    }

    ThermalFields ThermalPostprocessPlan::evaluate(const AssembledThermalModel& model,
                                                   const Vector<double>& temperature, const Vector<double>* previous,
                                                   std::optional<double> dt, std::uint64_t step,
                                                   std::optional<double> time, bool initial, bool includeFrame,
                                                   const EvaluatedThermalState* state,
                                                   const EvaluatedThermalState* previousState) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::problem::ThermalPostprocessPlan::evaluate",
                                    emberfield::NvtxColor::Yellow);
        auto& s = *impl_;
        const auto& definition = s.prepared_->bound()->data().definition_;
        if (state && (!time || *time != state->time())) {
            throw std::invalid_argument("后处理记录时刻错配");
        }
        if (temperature.size() != s.grid_->pointCount() || definition.time_.has_value() != time.has_value() ||
            (time && !std::isfinite(*time)) || (initial && (!definition.time_ || step != 0))) {
            throw std::invalid_argument("结果场身份或维度不符");
        }
        std::optional<field::FieldSnapshot> snapshot;
        double low = INFINITY, high = -INFINITY;
        if (includeFrame) {
            snapshot = evaluateThermalFields(temperature, step, time, initial, state);
            const auto& nodal = std::get<std::vector<double>>(snapshot->pointFields()[0].values_);
            const auto [minimum, maximum] = std::minmax_element(nodal.begin(), nodal.end());
            low = *minimum;
            high = *maximum;
        }
        else {
            systems::validateTemperatureState(temperature, s.prepared_->conditions()->constraints().dofs(),
                                              s.constraints(state));
            for (std::size_t first = 0; first < s.cells_.size();) {
                const auto count = std::min(definition.output_.limits_.batchCells_, s.cells_.size() - first);
                const auto statistics = s.cellWorkspace_->region(first, count, temperature);
                low = std::min(low, statistics.minimum_);
                high = std::max(high, statistics.maximum_);
                first += count;
            }
        }
        auto monitors = evaluateMonitors(temperature, state);
        auto energy = evaluateHeatBalance(model, temperature, previous, dt, initial, state, previousState);
        return {std::move(snapshot), std::move(energy), std::move(monitors), low, high};
    }

    ThermalFields ThermalPostprocessPlan::evaluate(const ThermalNumericState& numeric,
                                                   const Vector<double>& temperature, const Vector<double>* previous,
                                                   const EvaluatedThermalState* previousState, std::optional<double> dt,
                                                   std::uint64_t step, bool initial, bool includeFrame) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::problem::ThermalPostprocessPlan::evaluate",
                                    emberfield::NvtxColor::Yellow);
        return evaluate(numeric.model(), temperature, previous, dt, step, numeric.parameters().time(), initial,
                        includeFrame, &numeric.parameters(), previousState);
    }
} // namespace emberfield::problem
