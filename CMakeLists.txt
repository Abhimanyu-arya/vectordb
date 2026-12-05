cmake_minimum_required(VERSION 3.20)
project(vectordb LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Single-config generators (Ninja, Makefiles): default to Release.
# Visual Studio generators ignore this; build with --config Release instead.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(vectordb src/distance.cpp src/vector_store.cpp src/exact_search.cpp src/hnsw.cpp src/dataset_io.cpp)
target_include_directories(vectordb PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
enable_testing()
add_executable(test_distance tests/test_distance.cpp)
target_link_libraries(test_distance PRIVATE vectordb)
add_test(NAME distance COMMAND test_distance)

add_executable(test_vector_store tests/test_vector_store.cpp)
target_link_libraries(test_vector_store PRIVATE vectordb)
add_test(NAME vector_store COMMAND test_vector_store)

add_executable(test_exact_search tests/test_exact_search.cpp)
target_link_libraries(test_exact_search PRIVATE vectordb)
add_test(NAME exact_search COMMAND test_exact_search)

add_executable(test_hnsw tests/test_hnsw.cpp)
target_link_libraries(test_hnsw PRIVATE vectordb)
add_test(NAME hnsw COMMAND test_hnsw)

add_executable(test_dataset_io tests/test_dataset_io.cpp)
target_link_libraries(test_dataset_io PRIVATE vectordb)
add_test(NAME dataset_io COMMAND test_dataset_io)

add_executable(test_sift tests/test_sift.cpp)
target_link_libraries(test_sift PRIVATE vectordb)
add_test(NAME sift COMMAND test_sift ${CMAKE_SOURCE_DIR}/data/siftsmall)
add_executable(bench_sift tests/bench_sift.cpp)
target_link_libraries(bench_sift PRIVATE vectordb)
if(WIN32)
  target_link_libraries(bench_sift PRIVATE psapi)
endif()

add_executable(layer_stats tests/layer_stats.cpp)
target_link_libraries(layer_stats PRIVATE vectordb)