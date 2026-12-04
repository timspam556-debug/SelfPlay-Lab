cmake_minimum_required(VERSION 3.16)
project(selfplay_native LANGUAGES CXX)
add_library(selfplay_native SHARED search.cpp)
target_compile_features(selfplay_native PRIVATE cxx_std_17)
