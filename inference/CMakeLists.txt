cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(nba_inference LANGUAGES CXX)

# Require C++17 standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(USE_CUDA OFF CACHE BOOL "Disable CUDA" FORCE)
set(USE_CUDNN OFF CACHE BOOL "Disable cuDNN" FORCE)

# 1. Locate LibTorch
# (CMake will look for Torch in system paths or via Torch_DIR environment variable)
find_package(Torch REQUIRED)

# 2. Add header search paths
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${TORCH_INCLUDE_DIRS}
)

# 3. Define the executable target using main.cpp
add_executable(nba_engine src/main.cpp)

# 4. Link LibTorch libraries to our executable
target_link_libraries(nba_engine PRIVATE ${TORCH_LIBRARIES})

# Set C++ compiler flags for LibTorch compatibility
set_property(TARGET nba_engine PROPERTY CXX_STANDARD 17)