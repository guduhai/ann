cmake_minimum_required(VERSION 3.24)
project(customer_example LANGUAGES CXX)
# Source integration: HYPERVECTOR_ROOT/HYPERVECTOR_LIBRARY refer to customer's unchanged dependency.
set(EDGE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory(../../integration ann-edge)
add_executable(customer_example main.cpp)
target_link_libraries(customer_example PRIVATE AnnEdge::Adapter)
