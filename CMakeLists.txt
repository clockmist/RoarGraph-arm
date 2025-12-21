cmake_minimum_required(VERSION 3.17)

project(efanna2e)

option(USE_MKL "Use Intel MKL" OFF)

include_directories(${PROJECT_SOURCE_DIR}/include)

include_directories(${PROJECT_SOURCE_DIR}/thirdparty/robin-map/include)

add_subdirectory(thirdparty/robin-map)
include_directories(${PROJECT_SOURCE_DIR}/thirdparty/simde)

# --- SIMDe: header-only shim for x86 intrinsics on non-x86 ---
add_library(simde INTERFACE)
target_include_directories(simde INTERFACE ${PROJECT_SOURCE_DIR}/thirdparty/simde)
# 在 aarch64 上启用“原名别名”，让 _mm*/_mm256* 这类名字不需要逐一替换
if (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64")
  target_compile_definitions(simde INTERFACE SIMDE_ENABLE_NATIVE_ALIASES)
  
endif()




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

## ===== BLAS / LAPACK / LAPACKE（必须在 DiskANN 子目录之前准备好）=====
if (USE_MKL)
  find_package(MKL CONFIG REQUIRED)
  set(_LINALG_LIBS MKL::MKL)
  message(STATUS "Using Intel MKL for BLAS/LAPACK/LAPACKE")
else()
  # 强制偏向 OpenBLAS，避免退到系统老的 libblas
  set(BLA_VENDOR OpenBLAS)
  find_package(BLAS REQUIRED)
  find_package(LAPACK REQUIRED)
  # LAPACKE：优先 pkg-config，失败则直接找库
  find_library(LAPACKE_LIB NAMES lapacke REQUIRED)
  set(_LAPACKE_LIBS ${LAPACKE_LIB})
  set(_LINALG_LIBS
      ${BLAS_LIBRARIES}      # e.g. -lopenblas
      ${_LAPACKE_LIBS}       # -llapacke
      ${LAPACK_LIBRARIES})   # -llapack
  # ---- Force DiskANN's expected LAPACKELIB (fix -l@LAPACKELIB@) ----
  set(LAPACKELIB "lapacke" CACHE STRING "DiskANN LAPACKE lib name" FORCE)

  set(BLAS_LIBRARIES   "${BLAS_LIBRARIES}"   CACHE STRING "BLAS libs" FORCE)
  set(LAPACK_LIBRARIES "${LAPACK_LIBRARIES}" CACHE STRING "LAPACK libs" FORCE)
  message(STATUS "Using OpenBLAS/LAPACK/LAPACKE for linear algebra")
endif()


set(CMAKE_CXX_STANDARD 14)
# set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -DDEBUG -Wall -Wextra -march=native -mtune=native -fsanitize=address -lasan -fsanitize=leak")
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -DDEBUG -Wall -Wextra -march=native -mtune=native")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -Ofast -DNDEBUG -march=native -mtune=native -ftree-vectorize -Wall -DINFO")
# add_definitions (-std=c++14 -O3 -lboost -march=native -Wall -DINFO)

add_subdirectory(thirdparty/DiskANN)

target_link_libraries(diskann PUBLIC OpenMP::OpenMP_CXX)
target_link_libraries(diskann PUBLIC ${_LINALG_LIBS})

add_subdirectory(src)
add_subdirectory(tests)
