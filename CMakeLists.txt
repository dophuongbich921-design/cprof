cmake_minimum_required(VERSION 3.18)
project(cprof_agent LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED CUDA_TOOLKIT_ROOT)
    if(DEFINED ENV{CUDA_HOME})
        set(CUDA_TOOLKIT_ROOT "$ENV{CUDA_HOME}")
    elseif(EXISTS "/usr/local/cuda")
        set(CUDA_TOOLKIT_ROOT "/usr/local/cuda")
    endif()
endif()

find_path(CUPTI_INCLUDE_DIR
    NAMES cupti.h
    HINTS
        "${CUDA_TOOLKIT_ROOT}/extras/CUPTI/include"
        "${CUDA_TOOLKIT_ROOT}/targets/x86_64-linux/include"
        "${CUDA_TOOLKIT_ROOT}/targets/sbsa-linux/include"
        "${CUDA_TOOLKIT_ROOT}/include"
)

find_library(CUPTI_LIBRARY
    NAMES cupti libcupti.so.12 libcupti.so.13
    HINTS
        "${CUDA_TOOLKIT_ROOT}/extras/CUPTI/lib64"
        "${CUDA_TOOLKIT_ROOT}/targets/x86_64-linux/lib"
        "${CUDA_TOOLKIT_ROOT}/targets/sbsa-linux/lib"
        "${CUDA_TOOLKIT_ROOT}/lib64"
)

if(NOT CUPTI_INCLUDE_DIR OR NOT CUPTI_LIBRARY)
    message(FATAL_ERROR "CUPTI not found. Set -DCUDA_TOOLKIT_ROOT=/path/to/cuda")
endif()

message(STATUS "CUPTI include: ${CUPTI_INCLUDE_DIR}")
message(STATUS "CUPTI library: ${CUPTI_LIBRARY}")

set(CPROF_CUDA_MAJOR "12" CACHE STRING "CUDA major suffix for output library")

add_library(cprof_cupti SHARED agent/src/cupti_agent.cpp)
set_target_properties(cprof_cupti PROPERTIES
    OUTPUT_NAME "cprof_cupti_cuda${CPROF_CUDA_MAJOR}"
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
)
target_include_directories(cprof_cupti PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/agent/include"
    "${CUPTI_INCLUDE_DIR}"
    "${CUDA_TOOLKIT_ROOT}/include"
    "${CUDA_TOOLKIT_ROOT}/targets/x86_64-linux/include"
    "${CUDA_TOOLKIT_ROOT}/targets/sbsa-linux/include"
)
target_compile_options(cprof_cupti PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(cprof_cupti PRIVATE "${CUPTI_LIBRARY}" dl pthread rt)
