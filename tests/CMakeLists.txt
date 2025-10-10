set(CMAKE_CXX_STANDARD 17)

# 先找到 GTest
find_package(GTest REQUIRED)
include_directories(${GTEST_INCLUDE_DIRS})

# 如果你的主库在上一级定义了 ${PROJECT_NAME}，这里不需要再给它 target_link_libraries
#（tests 只需要链接 ${PROJECT_NAME}，SIMDe 会通过库的依赖传递过来）

# 各测试目标
add_executable(test_build_roargraph test_build_roargraph.cpp)
target_link_libraries(test_build_roargraph
  PRIVATE
    ${PROJECT_NAME}
    GTest::GTest GTest::Main
    pthread
    Boost::program_options
)

add_executable(test_search_roargraph test_search_roargraph.cpp)
target_link_libraries(test_search_roargraph
  PRIVATE
    ${PROJECT_NAME}
    GTest::GTest GTest::Main
    pthread
    Boost::program_options
)

add_executable(test_only_build_bipartite test_only_build_bipartite.cpp)
target_link_libraries(test_only_build_bipartite
  PRIVATE
    ${PROJECT_NAME}
    GTest::GTest GTest::Main
    pthread
    Boost::program_options
)

add_executable(test_search_bipartite test_search_bipartite.cpp)
target_link_libraries(test_search_bipartite
  PRIVATE
    ${PROJECT_NAME}
    GTest::GTest GTest::Main
    pthread
    Boost::program_options
)
