cmake_minimum_required(VERSION 3.18)
project(distribuocean_network_host_test LANGUAGES CXX)

find_package(Boost 1.83 CONFIG REQUIRED)
find_package(Threads REQUIRED)

add_executable(networkHostTestServer
    networkHostTestServer.cpp
    ../../src/camera.cpp
    ../../src/network/networkHost.cpp
    ../../src/network/networkSession.cpp
    ../../src/network/webSocketServer.cpp
    ../../src/network/packetWire.cpp
)
target_compile_features(networkHostTestServer PRIVATE cxx_std_20)
target_include_directories(networkHostTestServer PRIVATE ../../external/include)
target_link_libraries(networkHostTestServer PRIVATE Boost::headers Threads::Threads)
if(WIN32)
    target_compile_definitions(networkHostTestServer PRIVATE _WIN32_WINNT=0x0A00 WIN32_LEAN_AND_MEAN NOMINMAX)
    target_link_libraries(networkHostTestServer PRIVATE ws2_32 mswsock)
endif()
if(MSVC)
    target_compile_options(networkHostTestServer PRIVATE /W4 /EHsc)
else()
    target_compile_options(networkHostTestServer PRIVATE -Wall -Wextra -Wpedantic)
endif()
