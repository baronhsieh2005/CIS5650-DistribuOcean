#include "../../src/network/networkSession.hpp"
#include "../../src/network/packetWire.hpp"
#include "../../src/network/webSocketServer.hpp"
#include "../../src/config.h"

#include <boost/asio/signal_set.hpp>
#include <array>
#include <csignal>
#include <iostream>
#include <stdexcept>
#include <string>

namespace asio = boost::asio;
using asio::ip::tcp;
using Boids::NetworkSession;
using Boids::WebSocketServer;

namespace {
    constexpr std::size_t MAX_QUEUED_MESSAGES = 4;
    constexpr std::size_t MAX_MESSAGE_BYTES = Boids::NETWORK_PACKET_HEADER_BYTES + 2 * MAX_BOIDS_PER_PHONE * 6;

    uint32_t parseArgument(const char *argument, uint32_t maximum) {
        const std::string input(argument);
        std::size_t parsed = 0;
        const auto value = std::stoul(input, &parsed);
        if (parsed != input.size() || value > maximum || input.empty() || input[0] == '-') {
            throw std::invalid_argument("Invalid numeric argument");
        }
        return static_cast<uint32_t>(value);
    }

    std::vector<std::byte> makePacket(uint32_t cameraIndex, uint32_t sequence) {
        const Boids::PacketCameraData camera{
            {static_cast<float>(cameraIndex), -2.5f, 3.75f},
            {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1},
            936.0f
        };
        if (sequence == 0) {
            const std::array<std::byte, 6> newBytes{
                std::byte{0x00}, std::byte{0x00}, std::byte{0x80}, std::byte{0x80}, std::byte{0x34}, std::byte{0x12}
            };
            return Boids::serializeNetworkPacket(sequence, camera, {}, newBytes);
        }
        const std::array<std::byte, 6> updateBytes{
            std::byte{0x00}, std::byte{0x04}, std::byte{0x00}, std::byte{0xfe}, std::byte{0x00}, std::byte{0x01}
        };
        return Boids::serializeNetworkPacket(sequence, camera, updateBytes, {});
    }
}

int main(int argc, char **argv) {
    try {
        const auto port = static_cast<uint16_t>(argc > 1 ? parseArgument(argv[1], 65535) : 8765);
        const uint32_t expectedClients = argc > 2 ? parseArgument(argv[2], NUM_VIRTUAL_CAMERAS) : 2;
        asio::io_context ioContext;
        asio::signal_set signals(ioContext, SIGINT, SIGTERM);
        std::shared_ptr<WebSocketServer> server;
        NetworkSession session(NUM_VIRTUAL_CAMERAS, expectedClients, MAX_BOIDS_PER_PHONE,
            [&](auto clientId, auto message) { return server->send(clientId, std::move(message)); },
            [&](auto clientId) { server->disconnect(clientId); });
        server = std::make_shared<WebSocketServer>(ioContext, tcp::endpoint(asio::ip::address_v4::loopback(), port),
            MAX_QUEUED_MESSAGES, MAX_MESSAGE_BYTES,
            [&](auto clientId) {
                std::cout << "Connected " << clientId << std::endl;
                session.onConnected(clientId);
            },
            [&](auto clientId) {
                session.onDisconnected(clientId);
                std::cout << "Disconnected " << clientId << std::endl;
            },
            [&](auto clientId, auto message) {
                if (!session.onMessage(clientId, message)) {
                    return false;
                }
                std::cout << "Ready " << clientId << std::endl;
                if (session.allReady() && session.tryStart()) {
                    std::cout << "Streaming started" << std::endl;
                    for (uint32_t cameraIndex = 0; cameraIndex < expectedClients; ++cameraIndex) {
                        if (const auto target = session.clientForCamera(cameraIndex)) {
                            for (uint32_t sequence = 0; sequence < 2; ++sequence) {
                                if (!server->send(*target, makePacket(cameraIndex, sequence))) {
                                    break;
                                }
                            }
                        }
                    }
                }
                return true;
            });
        signals.async_wait([&](const boost::system::error_code &error, int) {
            if (!error) {
                server->stop();
            }
        });
        server->start();
        std::cout << "Listening on 127.0.0.1:" << server->port() << std::endl;
        ioContext.run();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
