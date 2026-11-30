cmake_minimum_required(VERSION 3.18)
project(distribuocean_session_test LANGUAGES CXX)

find_package(Boost 1.83 CONFIG REQUIRED)
find_package(Threads REQUIRED)

add_executable(networkSessionTestServer
    networkSessionTestServer.cpp
    ../../src/network/webSocketServer.cpp
    ../../src/network/packetWire.cpp
    ../../src/network/networkSession.cpp
)
target_compile_features(networkSessionTestServer PRIVATE cxx_std_20)
target_link_libraries(networkSessionTestServer PRIVATE Boost::headers Threads::Threads)
if(WIN32)
    target_compile_definitions(networkSessionTestServer PRIVATE _WIN32_WINNT=0x0A00 WIN32_LEAN_AND_MEAN NOMINMAX)
    target_link_libraries(networkSessionTestServer PRIVATE ws2_32 mswsock)
endif()
if(MSVC)
    target_compile_options(networkSessionTestServer PRIVATE /W4 /EHsc)
else()
    target_compile_options(networkSessionTestServer PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(networkSessionTest
    networkSessionTest.cpp
    ../../src/network/networkSession.cpp
)
target_compile_features(networkSessionTest PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(networkSessionTest PRIVATE /W4 /EHsc)
else()
    target_compile_options(networkSessionTest PRIVATE -Wall -Wextra -Wpedantic)
endif()
enable_testing()
add_test(NAME networkSessionTest COMMAND networkSessionTest)
