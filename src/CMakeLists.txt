set(CMAKE_CXX_STANDARD 17)

file(GLOB_RECURSE CPP_SOURCES *.cpp)

add_library(${PROJECT_NAME} ${CPP_SOURCES})
add_library(${PROJECT_NAME}_s STATIC ${CPP_SOURCES})

target_link_libraries(${PROJECT_NAME} PRIVATE simde)
target_link_libraries(${PROJECT_NAME}_s PRIVATE simde)

if (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64")
  target_compile_options(${PROJECT_NAME} PRIVATE -O3)
  target_compile_options(${PROJECT_NAME}_s PRIVATE -O3)
  
endif()

#install()