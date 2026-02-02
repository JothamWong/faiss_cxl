cmake_minimum_required(VERSION 3.10)
project(FaissExample)

set(CMAKE_CXX_STANDARD 14)

set(faiss_DIR "/local/jotham/faiss/build/faiss") 

find_package(faiss REQUIRED)
find_package(OpenMP REQUIRED)

add_executable(normal normal.cpp)
target_link_libraries(normal PRIVATE faiss OpenMP::OpenMP_CXX)

add_executable(pmem pmem.cpp)
target_link_libraries(pmem PRIVATE faiss OpenMP::OpenMP_CXX)