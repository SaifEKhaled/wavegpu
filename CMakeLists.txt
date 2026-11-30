cmake_minimum_required(VERSION 3.20)
project(wavegpu LANGUAGES CXX)

option(WAVE_ENABLE_CUDA "Build the CUDA propagators" ON)
option(WAVE_ENABLE_MPI "Build with MPI domain decomposition if MPI is found" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP REQUIRED)

add_library(wavecore
  src/model.cpp
  src/survey.cpp
  src/io.cpp
  src/cpu_propagator.cpp)
target_include_directories(wavecore PUBLIC include)
target_link_libraries(wavecore PUBLIC OpenMP::OpenMP_CXX)
target_compile_options(wavecore PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3 -march=native>)

# The backend factory sits in the executable so wavecore never depends on
# wavecuda (keeps static link order simple).
add_executable(wavegpu src/main.cpp src/propagator.cpp src/parallel.cpp)
target_link_libraries(wavegpu PRIVATE wavecore)

if(WAVE_ENABLE_MPI)
  find_package(MPI COMPONENTS CXX)
  if(MPI_CXX_FOUND)
    target_link_libraries(wavegpu PRIVATE MPI::MPI_CXX)
    target_compile_definitions(wavegpu PRIVATE WAVE_WITH_MPI)
  else()
    message(STATUS "MPI not found: building without domain decomposition")
  endif()
endif()

if(WAVE_ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # 86 = Ampere consumer (RTX 30xx, A10/A40); 80 = A100; 90 = H100
    set(CMAKE_CUDA_ARCHITECTURES 80 86 90)
  endif()
  find_package(CUDAToolkit REQUIRED)

  add_library(wavecuda
    src/cuda/cuda_propagator.cu
    src/cuda/half_propagator.cu
    src/cuda/bandwidth.cu
    src/cuda/rtm.cu)
  target_include_directories(wavecuda PUBLIC include)
  target_link_libraries(wavecuda PUBLIC wavecore CUDA::cudart)
  target_compile_options(wavecuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  target_compile_definitions(wavecuda PUBLIC WAVE_WITH_CUDA)

  target_link_libraries(wavegpu PRIVATE wavecuda)
  target_compile_definitions(wavegpu PRIVATE WAVE_WITH_CUDA)
endif()
