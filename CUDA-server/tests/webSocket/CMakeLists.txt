cmake_minimum_required(VERSION 3.18)
project(distribuocean_websocket_test LANGUAGES CXX)

find_package(Boost 1.83 CONFIG REQUIRED)
find_package(Threads REQUIRED)

add_executable(webSocketTestServer
    webSocketTestServer.cpp
    ../../src/network/webSocketServer.cpp
    ../../src/network/packetWire.cpp
)
target_compile_features(webSocketTestServer PRIVATE cxx_std_20)
target_link_libraries(webSocketTestServer PRIVATE Boost::headers Threads::Threads)
if(WIN32)
    target_compile_definitions(webSocketTestServer PRIVATE _WIN32_WINNT=0x0A00 WIN32_LEAN_AND_MEAN NOMINMAX)
    target_link_libraries(webSocketTestServer PRIVATE ws2_32 mswsock)
endif()
if(MSVC)
    target_compile_options(webSocketTestServer PRIVATE /W4 /EHsc)
else()
    target_compile_options(webSocketTestServer PRIVATE -Wall -Wextra -Wpedantic)
endif()
