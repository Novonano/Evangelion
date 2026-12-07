cmake_minimum_required(VERSION 3.16)
project(EvangelionDesktop LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Qt6 REQUIRED COMPONENTS Widgets WebSockets Network)

include(FetchContent)
FetchContent_Declare(FluentQt
  GIT_REPOSITORY https://github.com/calvinhxx/Fluent-Qt.git
  GIT_TAG 5b641d0bc0532c652ad32fc329c1544203f968b4)
set(FLUENT_QT_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(FLUENT_QT_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(FluentQt)

get_filename_component(EVANGELION_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

add_executable(ponto main.cpp)
target_compile_definitions(ponto PRIVATE EVANGELION_ROOT_DIR="${EVANGELION_ROOT_DIR}")
target_link_libraries(ponto PRIVATE Qt6::Widgets Qt6::WebSockets Qt6::Network FluentQt::FluentQt)
