cmake_minimum_required(VERSION 3.16)
project(selfplay_native LANGUAGES CXX)
add_library(selfplay_native SHARED search.cpp)
target_compile_features(selfplay_native PRIVATE cxx_std_17)
# Keep the ctypes DLL independent of MinGW runtime DLL search paths on Windows.
if(MINGW)
    target_link_options(selfplay_native PRIVATE -static)
endif()
