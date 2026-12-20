/**
 * @file src/Backend/Case/Validation.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 实现物性、选择器、分析模式与运行选项的聚合静态校验。
 *
 * @details 用于内存算例流程，与文件解析及结果发布解耦。
 */
#include <Backend/Case/Validation.cuh>
#include <Core/DataStructure/Instrumentation/NVTXProfiler.cuh>
#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace emberfield::problem {
    void validateLimits(const CaseLimits& limits) {
        if (!limits.maxBytes_ || !limits.maxValues_ || !limits.maxStringBytes_ || !limits.maxNesting_ ||
            !limits.maxSelectorDepth_ || !limits.maxDiagnostics_) {
            throw std::invalid_argument("算例资源限额必须为正");
        }
    }

    namespace {
        /**
         * @brief 聚合静态检查状态，只借用定义，不保存全局状态。
         * @code
         * Checker checker(limits);
         * @endcode
         */
        struct Checker {
            CaseLimits limits_; //!< 资源限制。
            Diagnostics report_; //!< 结果。
            std::size_t count_{}; //!< 已访问选择器/对象数。
            const CaseDefinition* definition_{}; //!< 借用算例，供时间覆盖检查。

            /*!
             * @brief 初始化独立检查状态。
             * @param[in] limits 正限额。
             * @pre 限额合法。
             * @note 无返回值。
             * @code
             * Checker v(limits);
             * @endcode
             */
            explicit Checker(CaseLimits limits) : limits_(limits), report_(limits.maxDiagnostics_) {}

            /*!
             * @brief 追加静态错误。
             * @param[in] code 错误码。
             * @param[in] path 路径。
             * @param[in] message 消息。
             * @pre 无。
             * @note 无返回值。
             * @code
             * error("INVALID","/","非法");
             * @endcode
             */
            void error(std::string code, const std::string& path, std::string message) {
                report_.add({Severity::Error, std::move(code), path, {}, {}, std::move(message), "按字段约定修正输入"});
            }

            /*!
             * @brief 消耗记录预算。
             * @param[in] path 路径。
             * @param[in] amount 记录数。
             * @pre 无。
             * @return 是否仍在限额内；失败同时追加诊断。
             * @code
             * if(!record("/")) return;
             * @endcode
             */
            bool record(const std::string& path, std::size_t amount = 1) {
                if (amount > limits_.maxValues_ - count_) {
                    error("RESOURCE_LIMIT", path, "算例对象数超过限额");
                    return false;
                }
                count_ += amount;
                return true;
            }

            /*!
             * @brief 检查文本长度。
             * @param[in] value 文本。
             * @param[in] path 路径。
             * @param[in] required 是否非空。
             * @pre 无。
             * @note 无返回值。
             * @code
             * text(id,"/id",true);
             * @endcode
             */
            void text(const std::string& value, const std::string& path, bool required = false) {
                if ((required && value.empty()) || value.size() > limits_.maxStringBytes_) {
                    error("INVALID_STRING", path, "字符串为空或超过长度限额");
                }
            }

            void scalar(const ScalarField& field, const std::string& path, int range = 0, bool temporal = false,
                        bool material = false) {
                const auto check = [&](double value, const std::string& p) {
                    if (!std::isfinite(value) || (range == 1 && value <= 0) || (range == 2 && value < 0)) {
                        error("INVALID_VALUE", p, "字段必须有限并满足物理范围约束");
                    }
                };
                if (const auto* value = std::get_if<ConstantScalar>(&field)) {
                    check(value->value_, path);
                    return;
                }
                const auto* function = std::get_if<expression::PreparedFunction>(&field);
                if (!function || function->definition().argument.empty()) {
                    error("INVALID_SCALAR_FUNCTION", path, "表达式缺少已准备的定义");
                    return;
                }
                if (!material && !temporal) {
                    error("INVALID_VALUE", path, "该字段必须使用直接给定的常量");
                    return;
                }
                if (temporal && definition_->analysis_.type_ == AnalysisType::Steady && !function->constantValue()) {
                    error("TIME_FIELD_UNSUPPORTED", path, "稳态工况必须为全域常量");
                }
                const auto& source = function->definition();
                const auto& program = function->program();
                if (!record(path + "/intervals", source.segments.size())) {
                    return;
                }
                text(source.argument, path + "/argument", true);
                text(source.fallback, path + "/default", true);
                double previousRight = -std::numeric_limits<double>::infinity();
                bool fallbackReachable = false;
                for (std::size_t i = 0; i < source.segments.size(); ++i) {
                    const auto p = path + "/expressions/" + std::to_string(i);
                    text(source.segments[i].expression, p, true);
                    const auto& segment = program.segments[i];
                    fallbackReachable |= segment.left > previousRight;
                    previousRight = segment.right;
                    const auto& code = segment.code;
                    if (code.count == 0) {
                        check(code.constant, p);
                    }
                }
                if (program.fallback.count == 0 &&
                    (fallbackReachable || previousRight < std::numeric_limits<double>::infinity())) {
                    check(program.fallback.constant, path + "/default");
                }
            }

            /*!
             * @brief 检查选择器结构、维数与递归预算。
             * @param[in] r 选择器。
             * @param[in] path 路径。
             * @param[in] expected 期望维数。
             * @param[in] depth 当前深度。
             * @pre depth从1开始。
             * @note 无返回值。
             * @code
             * selector(r,"/domain",2);
             * @endcode
             */
            void selector(const RegionSelector& r, const std::string& path, int expected, std::size_t depth = 1) {
                if (depth > limits_.maxSelectorDepth_) {
                    error("RESOURCE_LIMIT", path, "选择器过深");
                    return;
                }
                if (!record(path)) {
                    return;
                }
                if (r.kind_ == RegionKind::PhysicalGroup) {
                    if (r.dimension_ != expected || (r.tag_.has_value() == r.name_.has_value()) ||
                        !r.operands_.empty() || (r.tag_ && *r.tag_ <= 0)) {
                        error("INVALID_SELECTOR", path, "物理组维数或身份字段非法");
                    }
                    if (r.name_) {
                        text(*r.name_, path + "/name", true);
                    }
                }
                else {
                    if (r.kind_ != RegionKind::Union && r.kind_ != RegionKind::Intersection &&
                        r.kind_ != RegionKind::Difference) {
                        error("INVALID_SELECTOR", path, "未知选择器类型");
                        return;
                    }
                    if (r.dimension_ != -1 || r.tag_ || r.name_ || r.operands_.empty() ||
                        (r.kind_ == RegionKind::Difference && r.operands_.size() != 2)) {
                        error("INVALID_SELECTOR", path, "集合运算的参数或子项数非法");
                    }
                    if (r.operands_.size() > limits_.maxValues_ - count_) {
                        error("RESOURCE_LIMIT", path, "选择器子项过多");
                        return;
                    }
                    for (std::size_t i = 0; i < r.operands_.size(); ++i) {
                        selector(r.operands_[i], path + "/operands/" + std::to_string(i), expected, depth + 1);
                    }
                }
            }

            /*!
             * @brief 检查同类id唯一性。
             * @param[in] value id。
             * @param[in] path 路径。
             * @param[in] ids 当前类别集合。
             * @pre ids仅包含当前类别。
             * @note 无返回值，更新集合。
             * @code
             * id(value,"/id",ids);
             * @endcode
             */
            void id(const std::string& value, const std::string& path, std::unordered_set<std::string>& ids) {
                text(value, path, true);
                if (!ids.insert(value).second) {
                    error("DUPLICATE_ID", path, "同类id重复");
                }
            }
        };
    } // namespace

    bool usesTemperatureDependentMaterial(const Material& material, AnalysisType analysis) noexcept {
        if (material.conductivityRange_ || !materialConstant(material.conductivity_)) {
            return true;
        }
        if (analysis == AnalysisType::Steady) {
            return false;
        }
        const auto& capacity =
            material.volumetricHeatCapacity_ ? material.volumetricHeatCapacity_ : material.specificHeat_;
        const auto& range =
            material.volumetricHeatCapacity_ ? material.volumetricHeatCapacityRange_ : material.specificHeatRange_;
        return capacity && (range || !materialConstant(*capacity));
    }

    Diagnostics validateCase(const CaseDefinition& c, CaseLimits limits) {
        EMBERFIELD_NVTX_SCOPE_COLOR("emberfield::problem::validateCase", emberfield::NvtxColor::Yellow);
        validateLimits(limits);
        Checker v(limits);
        v.definition_ = &c;
        // 先检查总记录预算，再建立id集合，避免诊断路径触发不受控的二次分配。
        for (auto size : {c.materials_.size(), c.materialAssignments_.size(), c.sources_.size(), c.boundaries_.size(),
                          c.initialState_ ? c.initialState_->overrides_.size() : std::size_t{0},
                          c.output_.monitors_.size(), c.output_.fields_.size()}) {
            if (!v.record("/", size)) {
                return v.report_;
            }
        }
        if (c.schemaVersion_ != 1) {
            v.error("UNSUPPORTED_VERSION", "/schemaVersion", "只支持算例协议1");
        }
        v.text(c.name_, "/name");
        v.text(c.description_, "/description");
        if (!std::isfinite(c.coordinateScale_) || c.coordinateScale_ <= 0) {
            v.error("INVALID_VALUE", "/mesh/coordinateScale", "坐标缩放必须有限且严格正");
        }
        if (c.analysis_.type_ != AnalysisType::Steady && c.analysis_.type_ != AnalysisType::Transient) {
            v.error("INVALID_VALUE", "/analysis/type", "未知分析类型");
        }
        if (c.analysis_.space_ != SpaceModel::Planar2d && c.analysis_.space_ != SpaceModel::Solid3d) {
            v.error("UNSUPPORTED_CAPABILITY", "/analysis/space", "未知空间模型");
        }
        const int dimension = c.analysis_.space_ == SpaceModel::Solid3d ? 3 : 2;
        if ((dimension == 2 && !c.analysis_.thickness_) || (dimension == 3 && c.analysis_.thickness_)) {
            v.error("INVALID_VALUE", "/analysis/thickness", "二维必须指定厚度，三维禁止厚度");
        }
        if (c.analysis_.thickness_ && (!std::isfinite(*c.analysis_.thickness_) || *c.analysis_.thickness_ <= 0)) {
            v.error("INVALID_VALUE", "/analysis/thickness", "厚度必须有限且严格正");
        }
        if (!std::isfinite(c.analysis_.geometryTolerance_) || c.analysis_.geometryTolerance_ < 0) {
            v.error("INVALID_VALUE", "/analysis/geometryTolerance", "几何容差必须有限且非负");
        }
        v.selector(c.analysis_.domain_, "/analysis/domain", dimension);
        if (c.materials_.empty()) {
            v.error("MATERIAL_GAP", "/materials", "材料表不能为空");
        }
        if (c.materialAssignments_.empty()) {
            v.error("MATERIAL_GAP", "/materialAssignments", "材料分配不能为空");
        }
        std::unordered_set<std::string> materials;
        for (std::size_t i = 0; i < c.materials_.size(); ++i) {
            const auto& m = c.materials_[i];
            const auto p = "/materials/" + std::to_string(i);
            v.id(m.id_, p + "/id", materials);
            v.text(m.displayName_, p + "/displayName");
            v.scalar(m.conductivity_, p + "/conductivity", 1, false, true);
            const auto range = [&](const std::optional<std::array<double, 2>>& temperatures, bool present,
                                   const std::string& name) {
                if (temperatures &&
                    (!present || !std::isfinite((*temperatures)[0]) || !std::isfinite((*temperatures)[1]) ||
                     (*temperatures)[0] < 0 || (*temperatures)[0] >= (*temperatures)[1])) {
                    v.error("INVALID_VALUE", p + "/" + name + "/validTemperatureRange",
                            "有效温区需要对应材料字段，且须满足 0 <= min < max");
                }
            };
            range(m.conductivityRange_, true, "conductivity");
            range(m.specificHeatRange_, m.specificHeat_.has_value(), "specificHeat");
            range(m.volumetricHeatCapacityRange_, m.volumetricHeatCapacity_.has_value(), "volumetricHeatCapacity");
            if (m.density_.has_value() != m.specificHeat_.has_value() || (m.density_ && m.volumetricHeatCapacity_)) {
                v.error("INVALID_VALUE", p, "热容量两种表示互斥，密度与比热必须成对");
            }
            if (m.density_) {
                v.scalar(*m.density_, p + "/density", 1);
            }
            if (m.specificHeat_) {
                v.scalar(*m.specificHeat_, p + "/specificHeat", 1, false, true);
            }
            if (m.volumetricHeatCapacity_) {
                v.scalar(*m.volumetricHeatCapacity_, p + "/volumetricHeatCapacity", 1, false, true);
            }
            if (m.density_ && m.specificHeat_) {
                const auto* density = std::get_if<ConstantScalar>(&*m.density_);
                const auto specificHeat = materialConstant(*m.specificHeat_);
                if (density && specificHeat) {
                    const double capacity = density->value_ * *specificHeat;
                    if (!std::isfinite(capacity) || capacity <= 0) {
                        v.error("INVALID_VALUE", p, "体热容量乘积溢出、下溢为零或非正");
                    }
                }
            }
            if (c.analysis_.type_ == AnalysisType::Transient && !m.volumetricHeatCapacity_ &&
                !(m.density_ && m.specificHeat_)) {
                v.error("MISSING_FIELD", p, "瞬态材料必须提供热容量");
            }
        }
        std::unordered_set<std::string> ids;
        for (std::size_t i = 0; i < c.materialAssignments_.size(); ++i) {
            const auto& a = c.materialAssignments_[i];
            const auto p = "/materialAssignments/" + std::to_string(i);
            v.id(a.id_, p + "/id", ids);
            v.selector(a.region_, p + "/region", dimension);
            v.text(a.material_, p + "/material", true);
            if (!materials.contains(a.material_)) {
                v.error("UNKNOWN_MATERIAL", p + "/material", "引用的材料不存在");
            }
        }
        ids.clear();
        for (std::size_t i = 0; i < c.sources_.size(); ++i) {
            const auto& s = c.sources_[i];
            const auto p = "/sources/" + std::to_string(i);
            v.id(s.id_, p + "/id", ids);
            v.selector(s.region_, p + "/region", dimension);
            v.scalar(s.value_, p + "/value", 0, true);
        }
        ids.clear();
        for (std::size_t i = 0; i < c.boundaries_.size(); ++i) {
            const auto& b = c.boundaries_[i];
            const auto p = "/boundaries/" + std::to_string(i);
            v.id(b.id_, p + "/id", ids);
            v.selector(b.region_, p + "/region", dimension - 1);
            if (const auto* t = std::get_if<TemperatureBoundary>(&b.value_)) {
                v.scalar(t->temperature_, p + "/temperature", 2, true);
            }
            if (const auto* f = std::get_if<FluxBoundary>(&b.value_)) {
                v.scalar(f->flux_, p + "/flux", 0, true);
            }
            if (const auto* h = std::get_if<ConvectionBoundary>(&b.value_)) {
                v.scalar(h->coefficient_, p + "/coefficient", 2, true);
                v.scalar(h->ambientTemperature_, p + "/ambientTemperature", 2, true);
            }
        }
        if (c.naturalOverlap_ != NaturalOverlap::Error && c.naturalOverlap_ != NaturalOverlap::Add) {
            v.error("INVALID_VALUE", "/boundaryPolicy/naturalOverlap", "未知重叠策略");
        }
        const bool transient = c.analysis_.type_ == AnalysisType::Transient;
        if (transient != c.initialState_.has_value() || transient != c.time_.has_value()) {
            v.error("INVALID_MODE", "/", "瞬态必须提供初温和时间，稳态禁止两者");
        }
        if (c.initialState_) {
            v.scalar(c.initialState_->defaultTemperature_, "/initialState/defaultTemperature", 2);
            ids.clear();
            for (std::size_t i = 0; i < c.initialState_->overrides_.size(); ++i) {
                const auto& o = c.initialState_->overrides_[i];
                const auto p = "/initialState/overrides/" + std::to_string(i);
                v.id(o.id_, p + "/id", ids);
                v.selector(o.region_, p + "/region", dimension);
                v.scalar(o.temperature_, p + "/temperature", 2);
            }
        }
        if (c.time_) {
            const auto& t = *c.time_;
            if (!std::isfinite(t.start_) || !std::isfinite(t.end_) || !std::isfinite(t.step_) || t.step_ <= 0 ||
                t.end_ <= t.start_ || !t.maxSteps_) {
                v.error("INVALID_VALUE", "/time", "时间区间、步长或最大步数非法");
            }
            else {
                const long double count = std::ceil((static_cast<long double>(t.end_) - t.start_) / t.step_);
                if (!std::isfinite(count) || count > static_cast<long double>(t.maxSteps_)) {
                    v.error("RESOURCE_LIMIT", "/time", "计划时间步数超过maxSteps");
                }
                if (std::min(t.start_ + t.step_, t.end_) <= t.start_ ||
                    std::max(t.end_ - t.step_, t.start_) >= t.end_) {
                    v.error("INVALID_VALUE", "/time/step", "步长在当前时刻精度下无法推进");
                }
            }
        }
        if (!c.discretization_.order_) {
            v.error("INVALID_VALUE", "/discretization/order", "近似阶次必须为正整数");
        }
        const auto& nonlinear = c.nonlinearSolver_;
        if (!std::isfinite(nonlinear.relativeTolerance_) || nonlinear.relativeTolerance_ < 0 ||
            nonlinear.relativeTolerance_ >= 1 || !std::isfinite(nonlinear.absoluteTolerance_) ||
            nonlinear.absoluteTolerance_ <= 0 || !nonlinear.maxIterations_ || !std::isfinite(nonlinear.relaxation_) ||
            nonlinear.relaxation_ <= 0 || nonlinear.relaxation_ > 1) {
            v.error("INVALID_VALUE", "/nonlinearSolver", "非线性容差、迭代上限或松弛系数非法");
        }
        if (nonlinear.initialTemperature_ &&
            (c.analysis_.type_ != AnalysisType::Steady || !std::isfinite(*nonlinear.initialTemperature_) ||
             *nonlinear.initialTemperature_ < 0)) {
            v.error("INVALID_VALUE", "/nonlinearSolver/initialTemperature", "稳态初猜须为非负有限绝对温度");
        }
        const auto& s = c.linearSolver_;
        if (s.method_ != LinearMethod::BiCgStab && s.method_ != LinearMethod::Cg) {
            v.error("UNSUPPORTED_CAPABILITY", "/linearSolver/method", "未知线性方法");
        }
        const auto& pc = s.preconditioner_;
        const bool sor = pc.kind_ == PreconditionerKind::BlockSor;
        const bool ssor = pc.kind_ == PreconditionerKind::BlockSsor;
        const bool chol = pc.kind_ == PreconditionerKind::BlockCholesky;
        const bool simple = pc.kind_ == PreconditionerKind::Identity || pc.kind_ == PreconditionerKind::Diagonal;
        if (!simple && !sor && !ssor && !chol) {
            v.error("UNSUPPORTED_CAPABILITY", "/linearSolver/preconditioner/kind", "未知预条件子");
        }
        if (!pc.blockSize_ || pc.blockSize_ > 128 || !pc.maxDeviceBytes_ || !pc.localSweeps_ ||
            pc.localSweeps_ > INT_MAX || !std::isfinite(pc.omega_) || pc.omega_ <= 0 || pc.omega_ >= 2 ||
            (!sor && (pc.backward_ || pc.localSweeps_ != 1)) || ((simple || chol) && pc.omega_ != 1) ||
            (simple && (pc.blockSize_ != 32 || pc.maxDeviceBytes_ != 536870912))) {
            v.error("INVALID_VALUE", "/linearSolver/preconditioner", "预条件参数非法或不适用于该动作");
        }
        if (s.method_ == LinearMethod::Cg && sor) {
            v.error("INVALID_MODE", "/linearSolver/preconditioner", "单向SOR不满足CG的对称正定预条件契约");
        }
        if (!std::isfinite(s.relativeTolerance_) || !std::isfinite(s.absoluteTolerance_) || s.relativeTolerance_ < 0 ||
            s.absoluteTolerance_ < 0 || (s.relativeTolerance_ == 0 && s.absoluteTolerance_ == 0) || !s.maxIterations_) {
            v.error("INVALID_VALUE", "/linearSolver", "容差或迭代上限非法");
        }
        if ((s.initialGuess_ != InitialGuess::Zero && s.initialGuess_ != InitialGuess::PreviousStep) ||
            (!transient && s.initialGuess_ == InitialGuess::PreviousStep)) {
            v.error("INVALID_MODE", "/linearSolver/initialGuess", "当前分析不支持该初猜策略");
        }
        const auto& o = c.output_;
        std::unordered_set<std::string> fields;
        for (const auto field : o.fields_) {
            std::string f;
            try {
                f = outputFieldName(field);
            }
            catch (const std::invalid_argument&) {
                v.error("INVALID_VALUE", "/output/fields", "未知场枚举");
                continue;
            }
            if ((f != "temperature" && f != "temperatureGradient" && f != "heatFlux") || !fields.insert(f).second) {
                v.error("INVALID_VALUE", "/output/fields", "未知或重复场");
            }
        }
        if (!fields.contains("temperature")) {
            v.error("INVALID_VALUE", "/output/fields", "必须包含温度");
        }
        if (!std::isfinite(o.energy_.absoluteToleranceW_) || o.energy_.absoluteToleranceW_ < 0 ||
            !std::isfinite(o.energy_.relativeTolerance_) || o.energy_.relativeTolerance_ < 0) {
            v.error("INVALID_VALUE", "/output/energy", "非法热量容差");
        }
        const auto& l = o.limits_;
        if (!l.maxPoints_ || !l.maxCells_ || !l.maxHostBytes_ || !l.maxDeviceBytes_ || !l.batchCells_ ||
            !l.maxFrames_ || !l.maxMonitors_ || !l.maxOutputBytes_ || o.monitors_.size() > l.maxMonitors_) {
            v.error("RESOURCE_LIMIT", "/output/limits", "非法或超出输出预算");
        }
        ids.clear();
        for (const auto& m : o.monitors_) {
            const std::string p = "/output/monitors";
            v.id(m.id_, p + "/id", ids);
            if (const auto* n = std::get_if<NodeMonitor>(&m.value_)) {
                if (!n->nodeTag_) {
                    v.error("INVALID_VALUE", p, "节点标签必须为正");
                }
            }
            else if (const auto* q = std::get_if<PointMonitor>(&m.value_)) {
                if (!std::all_of(q->positionM_.begin(), q->positionM_.end(),
                                 [](double x) { return std::isfinite(x); }) ||
                    !std::isfinite(q->toleranceM_) || q->toleranceM_ < 0) {
                    v.error("INVALID_VALUE", p, "非法监测坐标或容差");
                }
            }
            else {
                const auto& r = std::get<RegionMonitor>(m.value_);
                v.selector(r.region_, p + "/region", dimension);
                fields.clear();
                if (r.statistics_.empty()) {
                    v.error("INVALID_VALUE", p, "统计量不能为空");
                }
                for (const auto statistic : r.statistics_) {
                    std::string f;
                    try {
                        f = regionStatisticName(statistic);
                    }
                    catch (const std::invalid_argument&) {
                        v.error("INVALID_VALUE", p, "未知统计枚举");
                        continue;
                    }
                    if ((f != "temperatureMin" && f != "temperatureMax" && f != "temperatureMean" &&
                         f != "storedEnergy") ||
                        !fields.insert(f).second || (!transient && f == "storedEnergy")) {
                        v.error("INVALID_VALUE", p, "未知、重复或不适用的统计量");
                    }
                }
            }
        }
        return v.report_;
    }
} // namespace emberfield::problem
