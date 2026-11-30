#include "../../src/network/networkSession.hpp"

#include <array>
#include <iostream>
#include <stdexcept>
#include <utility>

using Boids::NetworkSession;

namespace {
    using Message = std::pair<NetworkSession::ClientId, std::vector<std::byte>>;
    constexpr std::array<std::byte, 4> ready{
        std::byte{0x44}, std::byte{0x4f}, std::byte{1}, std::byte{2}
    };
    constexpr std::array<std::byte, 4> start{
        std::byte{0x44}, std::byte{0x4f}, std::byte{1}, std::byte{3}
    };

    void require(bool condition, const char *message) {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

    void testStartup() {
        std::vector<Message> sent;
        std::vector<NetworkSession::ClientId> disconnected;
        NetworkSession session(100, 2, 20000,
            [&](auto clientId, auto message) {
                sent.emplace_back(clientId, std::move(message));
                return true;
            },
            [&](auto clientId) { disconnected.push_back(clientId); });
        require(!session.tryStart(), "Empty session must not start");
        session.onConnected(11);
        session.onConnected(12);
        session.onConnected(13);
        require(disconnected == std::vector<NetworkSession::ClientId>{13}, "Full session must reject extra client");
        require(sent.size() == 2 && sent[0].second.size() == 16 && sent[1].second[4] == std::byte{1},
            "Assignments must use separate camera indices");
        require(!session.clientForCamera(0), "Mapping must not permit streaming before start");
        require(session.onMessage(11, ready), "Ready must be accepted");
        require(session.onMessage(11, ready), "Duplicate ready before start must be idempotent");
        require(!session.onMessage(99, ready), "Unknown client cannot become ready");
        require(!session.onMessage(12, start), "Client cannot send start");
        require(!session.tryStart(), "One ready client is not enough");
        session.onDisconnected(11);
        session.onConnected(14);
        require(sent.back().first == 14 && sent.back().second[4] == std::byte{0}, "Vacancy must reuse camera 0 before start");
        require(session.onMessage(12, ready), "Second participant ready");
        require(!session.tryStart(), "Replacement must become ready independently");
        require(session.onMessage(14, ready), "Replacement ready");
        require(session.allReady() && !session.isStreaming(), "Readiness must not automatically start session");
        require(session.tryStart() && session.isStreaming(), "Explicit start must open gate");
        require(sent.size() == 5 && sent[3].first == 14 && sent[4].first == 12 &&
            sent[3].second == std::vector<std::byte>(start.begin(), start.end()) &&
            sent[4].second == sent[3].second, "Start must be queued to all participants");
        require(session.clientForCamera(0) == 14 && session.clientForCamera(1) == 12 &&
            !session.clientForCamera(2), "Streaming mapping must preserve assignment");
        require(!session.tryStart() && !session.onMessage(12, ready), "Cannot start twice or accept ready during streaming");
        session.onDisconnected(14);
        session.onConnected(15);
        require(!session.clientForCamera(0) && session.clientForCamera(1) == 12 && disconnected.back() == 15,
            "Post-start vacancy must not be reused");
    }

    void testFailedStart() {
        std::vector<NetworkSession::ClientId> disconnected;
        NetworkSession *owner = nullptr;
        NetworkSession session(2, 2, 20000,
            [&](auto clientId, auto message) {
                if (clientId == 2 && message.size() == start.size()) {
                    owner->onDisconnected(clientId);
                    return false;
                }
                return true;
            },
            [&](auto clientId) {
                disconnected.push_back(clientId);
                owner->onDisconnected(clientId);
            });
        owner = &session;
        session.onConnected(1);
        session.onConnected(2);
        require(session.onMessage(1, ready) && session.onMessage(2, ready), "Both clients must be ready");
        require(!session.tryStart() && !session.isStreaming() && !session.clientForCamera(0),
            "Partial start failure must never open gate");
        require(disconnected == std::vector<NetworkSession::ClientId>{1}, "Remaining participant must be disconnected");
        session.onConnected(3);
        require(disconnected.back() == 3 && !session.tryStart(), "Failed startup is terminal");
    }

    void testAssignmentFailure() {
        NetworkSession *owner = nullptr;
        NetworkSession session(1, 1, 1,
            [&](auto clientId, auto) {
                if (clientId == 1) {
                    owner->onDisconnected(clientId);
                    return false;
                }
                return true;
            },
            [&](auto clientId) { owner->onDisconnected(clientId); });
        owner = &session;
        session.onConnected(1);
        require(!session.onMessage(1, ready), "Failed assignment must leave no participant");
        session.onConnected(2);
        require(session.onMessage(2, ready) && session.tryStart() && session.clientForCamera(0) == 2,
            "Replacement must receive freed assignment");
    }

    void testInvalidConfiguration() {
        auto send = [](auto, auto) { return true; };
        auto disconnect = [](auto) {};
        for (const auto &values : std::array<std::array<uint32_t, 3>, 4>{{
            {100, 0, 20000}, {1, 2, 20000}, {100, 1, 0}, {100, 1, 32768}
        }}) {
            bool rejected = false;
            try {
                NetworkSession session(values[0], values[1], values[2], send, disconnect);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            require(rejected, "Invalid configuration must be rejected");
        }
    }
}

int main() {
    try {
        testStartup();
        testFailedStart();
        testAssignmentFailure();
        testInvalidConfiguration();
        std::cout << "4 network session state tests passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
