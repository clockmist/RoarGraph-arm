cmake_minimum_required(VERSION 3.17)

project(efanna2e)


include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_SOURCE_DIR}/thirdparty/robin-map/include)
include_directories(${PROJECT_SOURCE_DIR}/thirdparty/simde)

# --- SIMDe: header-only shim for x86 intrinsics on non-x86 ---
add_library(simde INTERFACE)
target_include_directories(simde INTERFACE ${PROJECT_SOURCE_DIR}/thirdparty/simde)
# 在 aarch64 上启用“原名别名”，让 _mm*/_mm256* 这类名字不需要逐一替换
if (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64")
  target_compile_definitions(simde INTERFACE SIMDE_ENABLE_NATIVE_ALIASES)
  
endif()

add_subdirectory(thirdparty/robin-map)
add_subdirectory(thirdparty/DiskANN)

set(Boost_INCLUDEDIRS "/usr/include/boost")
set(Boost_ROOT "/usr/include")
set(Boost_DIR "/usr/include/boost")

# set(Boost_NO_SYSTEM_PATHS OFF)
find_package(Boost COMPONENTS program_options REQUIRED)
message(STATUS "Boost_INCLUDE_DIRS: ${Boost_INCLUDE_DIRS}")
include_directories(${Boost_INCLUDE_DIR})
#OpenMP
find_package(OpenMP)
if (OPENMP_FOUND)
    set (CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
else()
    message(FATAL_ERROR "no OpenMP supprot")
endif()
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-builtin-malloc -fno-builtin-calloc -fno-builtin-realloc -fno-builtin-free")

# set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -DDEBUG -Wall -Wextra -march=native -mtune=native -fsanitize=address -lasan -fsanitize=leak")
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -DDEBUG -Wall -Wextra -march=native -mtune=native")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -Ofast -DNDEBUG -march=native -mtune=native -ftree-vectorize -Wall -DINFO")
# add_definitions (-std=c++14 -O3 -lboost -march=native -Wall -DINFO)

add_subdirectory(src)
add_subdirectory(tests)
