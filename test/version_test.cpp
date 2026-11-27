#include <Backend/version.cuh>

#include <gtest/gtest.h>


TEST(VersionTest, returnsInitialProjectVersion) {
    const auto currentVersion = emberfield::version();
    EXPECT_EQ(currentVersion.major_, 0);
    EXPECT_EQ(currentVersion.minor_, 1);
    EXPECT_EQ(currentVersion.patch_, 0);
}
