/**
 * @file src/Core/DataStructure/Case/OutputOptions.cu
 * @author Mgepahmge (https://github.com/Mgepahmge)
 * @brief 类型化输出值与文件协议名字的独立映射。
 *
 * @details 提供可跨计算层使用的数据表示及资源约定。
 */
#include <Core/DataStructure/Case/Definition.cuh>
#include <stdexcept>

namespace emberfield::problem {
    std::string_view outputFieldName(OutputField value) {
        switch (value) {
        case OutputField::Temperature:
            return "temperature";
        case OutputField::TemperatureGradient:
            return "temperatureGradient";
        case OutputField::HeatFlux:
            return "heatFlux";
        }
        throw std::invalid_argument("未知物理场枚举");
    }

    std::string_view regionStatisticName(RegionStatistic value) {
        switch (value) {
        case RegionStatistic::TemperatureMin:
            return "temperatureMin";
        case RegionStatistic::TemperatureMax:
            return "temperatureMax";
        case RegionStatistic::TemperatureMean:
            return "temperatureMean";
        case RegionStatistic::StoredEnergy:
            return "storedEnergy";
        }
        throw std::invalid_argument("未知区域统计枚举");
    }
} // namespace emberfield::problem
