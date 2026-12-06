#include "../../src/network/networkSession.hpp"

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>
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
        std::vector<std::pair<NetworkSession::ClientId, std::string>> observations;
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
            },
            [&](auto clientId, const char *reason, std::size_t) { observations.emplace_back(clientId, reason); });
        owner = &session;
        session.onConnected(1);
        session.onConnected(2);
        require(session.onMessage(1, ready) && session.onMessage(2, ready), "Both clients must be ready");
        require(!session.tryStart() && !session.isStreaming() && !session.clientForCamera(0),
            "Partial start failure must never open gate");
        require(disconnected == std::vector<NetworkSession::ClientId>{1}, "Remaining participant must be disconnected");
        require(observations.size() == 2 && observations[0].first == 2 && observations[0].second == "START send failed" &&
            observations[1].first == 1 && observations[1].second == "START barrier failed",
            "Synchronous departure during send must not erase the initiating diagnostic client ID");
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

    void testDiagnostics() {
        struct Observation { NetworkSession::ClientId clientId; std::string reason; std::size_t bytes; };
        std::vector<Observation> observations;
        std::vector<NetworkSession::ClientId> disconnected;
        NetworkSession session(2, 1, 20000, [](auto, auto) { return true; },
            [&](auto clientId) { disconnected.push_back(clientId); },
            [&](auto clientId, const char *reason, std::size_t bytes) {
                observations.push_back({clientId, reason, bytes});
            });
        require(std::string(session.phaseName()) == "collecting", "Diagnostic phase must begin collecting");
        session.onConnected(1);
        require(session.cameraForClient(1) == 0 && !session.clientForCamera(0),
            "Diagnostic assignment lookup must not open the streaming mapping");
        session.onConnected(2);
        require(disconnected == std::vector<NetworkSession::ClientId>{2} &&
            observations.back().reason == "session participant limit reached", "Full cohort reason must be observed");
        require(!session.onMessage(1, std::span<const std::byte>()) &&
            observations.back().reason == "READY message length mismatch" && observations.back().bytes == 0,
            "Empty control rejection must preserve its byte count");
        auto badVersion = ready;
        badVersion[2] = std::byte{2};
        require(!session.onMessage(1, badVersion) &&
            observations.back().reason == "READY message prefix or version mismatch" && observations.back().bytes == 4,
            "Invalid control prefix must have a distinct diagnostic");
        require(!session.onMessage(1, start) &&
            observations.back().reason == "unexpected client control type; expected READY", "Control type must be distinguished");
        require(!session.onMessage(99, ready) && observations.back().clientId == 99 &&
            observations.back().reason == "READY received from unassigned client", "Unknown client must be identified");
        require(session.onMessage(1, ready) && session.tryStart(), "Observations must not prevent valid startup");
        require(std::string(session.phaseName()) == "streaming" && session.cameraForClient(1) == 0,
            "Streaming phase and diagnostic mapping must agree");
        require(!session.onMessage(1, ready) &&
            observations.back().reason == "session control received outside collecting phase", "Wrong phase must be diagnosed");
        session.onConnected(3);
        require(disconnected.back() == 3 && observations.back().reason == "session does not accept late clients",
            "Late arrival must retain terminal-session policy");
        session.onDisconnected(1);
        require(!session.cameraForClient(1), "Diagnostic lookup must not retain a departed assignment");
    }

    void testDiagnosticFailureIsolation() {
        std::vector<NetworkSession::ClientId> disconnected;
        NetworkSession session(1, 1, 20000, [](auto, auto) { return true; },
            [&](auto clientId) { disconnected.push_back(clientId); },
            [](auto, const char *, std::size_t) { throw std::runtime_error("observer unavailable"); });
        session.onConnected(1);
        session.onConnected(2);
        require(disconnected == std::vector<NetworkSession::ClientId>{2}, "Observer failure must not cancel rejection");
        require(!session.onMessage(1, start), "Observer failure must not accept invalid control");
        require(session.onMessage(1, ready) && session.tryStart(), "Observer failure must not change valid startup");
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
        testDiagnostics();
        testDiagnosticFailureIsolation();
        std::cout << "6 network session state tests passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
