#include "../../src/network/packetWire.hpp"
#include "../../src/network/webSocketServer.hpp"
#include "../../src/config.h"

#include <boost/asio/signal_set.hpp>
#include <boost/asio/steady_timer.hpp>
#include <array>
#include <chrono>
#include <csignal>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace asio = boost::asio;
using asio::ip::tcp;
using Boids::WebSocketServer;

namespace {
    constexpr std::size_t MAX_QUEUED_MESSAGES = 4;
    constexpr std::size_t MAX_MESSAGE_BYTES = Boids::NETWORK_PACKET_HEADER_BYTES + 2 * MAX_BOIDS_PER_PHONE * 6;

    std::vector<std::byte> makePacket(WebSocketServer::ClientId clientId, uint32_t sequence) {
        const Boids::PacketCameraData camera{
            {static_cast<float>(clientId), -2.5f, 3.75f},
            {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
            936.0f
        };
        if (sequence == 0) {
            return Boids::serializeNetworkPacket(sequence, camera, {}, {});
        }
        if (sequence == 1) {
            const std::array<std::byte, 6> updateBytes{
                std::byte{0x00}, std::byte{0x04}, std::byte{0x00}, std::byte{0xfe}, std::byte{0x00}, std::byte{0x01}
            };
            const std::array<std::byte, 12> newBytes{
                std::byte{0x00}, std::byte{0x00}, std::byte{0x80}, std::byte{0x40}, std::byte{0x34}, std::byte{0x12},
                std::byte{0x01}, std::byte{0x80}, std::byte{0x55}, std::byte{0xaa}, std::byte{0x78}, std::byte{0x56}
            };
            return Boids::serializeNetworkPacket(sequence, camera, updateBytes, newBytes);
        }
        const std::vector<std::byte> updateBytes(MAX_BOIDS_PER_PHONE * 6, std::byte{0x35});
        const std::vector<std::byte> newBytes(MAX_BOIDS_PER_PHONE * 6, std::byte{0xa7});
        return Boids::serializeNetworkPacket(sequence, camera, updateBytes, newBytes);
    }
}

int main(int argc, char **argv) {
    try {
        const std::string portArgument = argc > 1 ? argv[1] : "8765";
        std::size_t parsed = 0;
        const auto port = std::stoul(portArgument, &parsed);
        const std::string mode = argc > 2 ? argv[2] : "normal";
        if (argc > 3 || parsed != portArgument.size() || port > 65535 ||
            (mode != "normal" && mode != "overflow" && mode != "shutdown")) {
            throw std::invalid_argument("Usage: webSocketTestServer [port] [normal|overflow|shutdown]");
        }

        asio::io_context ioContext;
        asio::signal_set signals(ioContext, SIGINT, SIGTERM);
        asio::steady_timer shutdownTimer(ioContext);
        std::shared_ptr<WebSocketServer> server;
        const auto stop = [&]() {
            server->stop();
            signals.cancel();
            shutdownTimer.cancel();
        };
        server = std::make_shared<WebSocketServer>(ioContext,
            tcp::endpoint(asio::ip::address_v4::loopback(), static_cast<uint16_t>(port)),
            MAX_QUEUED_MESSAGES, MAX_MESSAGE_BYTES,
            [&](WebSocketServer::ClientId clientId) {
                std::cout << "Connected " << clientId << std::endl;
                if (mode == "overflow" && clientId == 2) {
                    for (uint32_t sequence = 0; sequence <= MAX_QUEUED_MESSAGES; sequence++) {
                        const bool accepted = server->send(clientId, makePacket(clientId, sequence));
                        if (accepted != (sequence < MAX_QUEUED_MESSAGES)) {
                            throw std::runtime_error("Unexpected queue limit behavior");
                        }
                    }
                    if (server->send(clientId, makePacket(clientId, 0))) {
                        throw std::runtime_error("Closed client accepted another message");
                    }
                    std::cout << "Overflow isolated " << clientId << std::endl;
                    return;
                }
                for (uint32_t sequence = 0; sequence < 3; sequence++) {
                    if (!server->send(clientId, makePacket(clientId, sequence))) {
                        throw std::runtime_error("Failed to queue a synthetic packet");
                    }
                }
                if (mode == "shutdown") {
                    shutdownTimer.expires_after(std::chrono::milliseconds(500));
                    shutdownTimer.async_wait([&](const boost::system::error_code &error) {
                        if (!error) {
                            stop();
                        }
                    });
                }
            },
            [](WebSocketServer::ClientId clientId) {
                std::cout << "Disconnected " << clientId << std::endl;
            });
        if (server->send(0, makePacket(0, 0))) {
            throw std::runtime_error("Unknown client accepted a message");
        }
        signals.async_wait([&](const boost::system::error_code &error, int) {
            if (!error) {
                stop();
            }
        });
        server->start();
        std::cout << "Listening on 127.0.0.1:" << server->port() << std::endl;
        ioContext.run();
        std::cout << "Server stopped" << std::endl;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
