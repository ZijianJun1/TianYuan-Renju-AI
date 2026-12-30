cmake_minimum_required(VERSION 3.22.1)
project(renju_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(renju_engine SHARED
    renju_engine.cpp
    renju_jni.cpp
)

target_compile_options(renju_engine PRIVATE
    -O3
    -ffast-math
    -fvisibility=hidden
    -Wno-unused-function
    -Wno-unused-variable
)

find_library(log-lib log)
target_link_libraries(renju_engine ${log-lib})
