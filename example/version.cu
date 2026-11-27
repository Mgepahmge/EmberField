#include <Backend/version.cuh>

#include <iostream>


int main() {
    const auto currentVersion = emberfield::version();
    std::cout << "Example 1: EmberField library version " << currentVersion.major_ << '.' << currentVersion.minor_
              << '.' << currentVersion.patch_ << '\n';
    return 0;
}
