cmake_minimum_required(VERSION 3.20)
project(vectordb LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(vectordb src/distance.cpp)
target_include_directories(vectordb PUBLIC include)

enable_testing()
add_executable(test_distance tests/test_distance.cpp)
target_link_libraries(test_distance PRIVATE vectordb)
add_test(NAME distance COMMAND test_distance)