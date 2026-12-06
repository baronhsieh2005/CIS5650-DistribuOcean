#include "networkHost.hpp"
#include "networkSession.hpp"
#include "webSocketServer.hpp"
#include "../config.h"

#include <boost/asio/post.hpp>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <deque>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <syncstream>
#include <thread>
#include <utility>

namespace asio = boost::asio;
using asio::ip::tcp;
using namespace Boids;

namespace {
    constexpr std::size_t MAX_UNACKNOWLEDGED_PACKETS = 8;
    constexpr std::size_t MAX_QUEUED_MESSAGES = MAX_UNACKNOWLEDGED_PACKETS + 1;
    constexpr std::size_t MAX_MESSAGE_BYTES = NETWORK_PACKET_HEADER_BYTES + 2 * MAX_BOIDS_PER_PHONE * 6;

    class NetworkHost {
    public:
        NetworkHost(uint32_t cameraCount, uint32_t expectedClients, uint16_t port)
            : session(cameraCount, expectedClients, MAX_BOIDS_PER_PHONE,
                [this](auto clientId, auto message) { return server->send(clientId, std::move(message)); },
                [this](auto clientId) { server->disconnect(clientId, "session policy disconnect"); },
                [this](auto clientId, const char *reason, std::size_t bytes) { recordRejection(clientId, reason, bytes); }),
            pending(expectedClients), cameraPoses(expectedClients) {
            server = std::make_shared<WebSocketServer>(ioContext,
                tcp::endpoint(asio::ip::address_v4::loopback(), port),
                MAX_QUEUED_MESSAGES, MAX_MESSAGE_BYTES,
                [this](auto clientId) {
                    session.onConnected(clientId);
                    const auto cameraIndex = session.cameraForClient(clientId);
                    if (cameraIndex) {
                        std::lock_guard<std::mutex> lock(pendingLock);
                        auto &packet = pending[*cameraIndex];
                        packet.clientId = clientId;
                        packet.firstFailure = nullptr;
                        packet.firstFailureMs = 0;
                        logState(clientId, *cameraIndex, packet, "assigned", "camera assigned",
                            0, -1, std::nullopt, session.phaseName());
                    }
                },
                [this](auto clientId) {
                    onDisconnected(clientId);
                },
                [this](auto clientId, auto message) {
                    return onMessage(clientId, message);
                });
            listeningPort = server->port();
            server->start();
            ioThread = std::thread([this] {
                try {
                    ioContext.run();
                    if (!stopping.load()) {
                        std::cerr << "[network-s1] component=host event=event-loop-exited reason=\"unexpected event loop exit\"\n";
                        failed.store(true);
                    }
                } catch (const std::exception &error) {
                    std::cerr << "Network event loop failed: " << error.what() << '\n';
                    failed.store(true);
                    ioContext.stop();
                }
                streaming.store(false);
            });
        }

        ~NetworkHost() {
            stopping.store(true);
            if (ioThread.joinable()) {
                try {
                    asio::post(ioContext, [this] { server->stop(); });
                } catch (...) {
                    ioContext.stop();
                }
                ioThread.join();
            }
        }

        bool isStreaming() const { return streaming.load() && !failed.load(); }
        bool hasFailed() const { return failed.load(); }
        uint16_t port() const { return listeningPort; }

        bool consumeCameraPose(uint32_t cameraIndex, CameraPose &pose) {
            std::lock_guard<std::mutex> lock(cameraPoseLock);
            if (cameraIndex >= cameraPoses.size() || !cameraPoses[cameraIndex]) return false;
            pose = *cameraPoses[cameraIndex];
            cameraPoses[cameraIndex].reset();
            return true;
        }

        bool wantsCamera(uint32_t cameraIndex) {
            std::lock_guard<std::mutex> lock(pendingLock);
            return isStreaming() && cameraIndex < pending.size() && pending[cameraIndex].active;
        }

        void submit(uint32_t cameraIndex, uint32_t sequence, const PacketCameraData &camera,
            std::span<const std::byte> updateBytes, std::span<const std::byte> newBytes) {
            if (!wantsCamera(cameraIndex)) {
                return;
            }
            std::vector<std::byte> message;
            try {
                message = serializeNetworkPacket(sequence, camera, updateBytes, newBytes);
            } catch (const std::exception &error) {
                std::cerr << "Camera " << cameraIndex << " packet serialization failed: " << error.what() << '\n';
                enqueue(cameraIndex, sequence, {}, true, "packet serialization failed");
                return;
            }
            enqueue(cameraIndex, sequence, std::move(message), false);
        }

    private:
        struct PendingPacket {
            std::deque<std::vector<std::byte>> messages;
            uint64_t submitted = 0;
            uint64_t sent = 0;
            uint64_t acknowledged = 0;
            std::optional<WebSocketServer::ClientId> clientId;
            const char *firstFailure = nullptr;
            double firstFailureMs = 0;
            bool active = false;
            bool scheduled = false;
            bool abort = false;
        };

        double elapsedMs() const {
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - createdAt).count();
        }

        void rememberFailure(PendingPacket &packet, const char *reason) {
            if (packet.firstFailure) return;
            packet.firstFailure = reason;
            packet.firstFailureMs = elapsedMs();
        }

        // Call with pendingLock held. Counters describe N1 packets, not transport completion.
        void logState(WebSocketServer::ClientId clientId, uint32_t cameraIndex, const PendingPacket &packet,
            const char *event, const char *reason, std::size_t bytes = 0, int field = -1,
            std::optional<uint64_t> observedSequence = std::nullopt, const char *phase = nullptr) const noexcept {
            try {
                std::osyncstream log(std::cerr);
                log << "[network-s1] component=host event=" << event << " client=" << clientId
                    << " camera=" << cameraIndex << " hostMs=" << elapsedMs() << " reason=" << std::quoted(reason)
                    << " submittedPackets=" << packet.submitted << " socketQueuedPackets=" << packet.sent
                    << " acknowledgedPackets=" << packet.acknowledged
                    << " outstandingPackets=" << packet.submitted - packet.acknowledged
                    << " handoffQueuedPackets=" << packet.messages.size()
                    << " lastSubmittedSequence=" << (packet.submitted ? std::to_string(packet.submitted - 1) : "none")
                    << " lastSocketQueuedSequence=" << (packet.sent ? std::to_string(packet.sent - 1) : "none")
                    << " lastAcknowledgedSequence=" << (packet.acknowledged ? std::to_string(packet.acknowledged - 1) : "none")
                    << " active=" << packet.active << " limit=" << MAX_UNACKNOWLEDGED_PACKETS;
                if (packet.firstFailure) {
                    log << " firstApplicationFailure=" << std::quoted(packet.firstFailure)
                        << " firstApplicationFailureMs=" << packet.firstFailureMs;
                }
                if (bytes) log << " messageBytes=" << bytes;
                if (field >= 0) log << " poseField=" << field;
                if (observedSequence) log << " observedSequence=" << *observedSequence;
                if (phase) log << " phase=" << phase;
                log << '\n';
            } catch (...) {
                // Diagnostics must not interfere with packet processing or cleanup.
            }
        }

        bool recordRejection(WebSocketServer::ClientId clientId, const char *reason,
            std::size_t bytes = 0, int field = -1) {
            const auto cameraIndex = session.cameraForClient(clientId);
            std::lock_guard<std::mutex> lock(pendingLock);
            if (cameraIndex) {
                auto &packet = pending[*cameraIndex];
                rememberFailure(packet, reason);
                logState(clientId, *cameraIndex, packet, "rejected", reason, bytes, field, std::nullopt, session.phaseName());
            } else {
                try {
                    std::osyncstream(std::cerr) << "[network-s1] component=host event=rejected client=" << clientId
                        << " camera=none hostMs=" << elapsedMs() << " reason=" << std::quoted(reason)
                        << " phase=" << session.phaseName() << " messageBytes=" << bytes << '\n';
                } catch (...) {}
            }
            return false;
        }

        static bool hasControlType(std::span<const std::byte> message, unsigned char type) {
            return message.size() >= 4 && message[0] == std::byte{0x44} &&
                message[1] == std::byte{0x4f} && message[2] == std::byte{1} &&
                message[3] == static_cast<std::byte>(type);
        }
        static bool isAck(std::span<const std::byte> message) { return hasControlType(message, 4); }
        static bool isCamPose(std::span<const std::byte> message) { return hasControlType(message, 5); }

        bool receiveCameraPose(WebSocketServer::ClientId clientId, std::span<const std::byte> message) {
            if (message.size() != 32) return recordRejection(clientId, "camera pose length mismatch", message.size());
            float values[7];
            for (unsigned i = 0; i < 7; ++i) {
                uint32_t bits = 0;
                for (unsigned j = 0; j < 4; ++j)
                    bits |= std::to_integer<uint32_t>(message[4 + i * 4 + j]) << (8 * j);
                values[i] = std::bit_cast<float>(bits);
                if (!std::isfinite(values[i])) return recordRejection(clientId, "camera pose field not finite", message.size(), static_cast<int>(i));
            }
            glm::quat rotation(values[6], values[3], values[4], values[5]);
            const float norm = glm::dot(rotation, rotation);
            if (!std::isfinite(norm) || norm < 0.000001f)
                return recordRejection(clientId, "camera pose quaternion invalid", message.size());
            CameraPose pose{glm::vec3(values[0], values[1], values[2]), glm::normalize(rotation)};
            for (uint32_t i = 0; i < cameraPoses.size(); ++i) {
                if (session.clientForCamera(i) == clientId) {
                    std::lock_guard<std::mutex> lock(cameraPoseLock);
                    cameraPoses[i] = pose;
                    return true;
                }
            }
            return recordRejection(clientId, "camera pose has no assigned camera", message.size());
        }

        bool onMessage(WebSocketServer::ClientId clientId, std::span<const std::byte> message) {
            if (session.isStreaming()) {
                if (isAck(message)) {
                    return acknowledge(clientId, message);
                }
                if (isCamPose(message)) {
                    return receiveCameraPose(clientId, message);
                }
            }
            if (!session.onMessage(clientId, message)) {
                return false;
            }
            if (session.allReady()) {
                if (!session.tryStart()) {
                    failed.store(true);
                    return false;
                }
                {
                    std::lock_guard<std::mutex> lock(pendingLock);
                    for (uint32_t cameraIndex = 0; cameraIndex < pending.size(); ++cameraIndex) {
                        pending[cameraIndex].clientId = session.clientForCamera(cameraIndex);
                        pending[cameraIndex].active = pending[cameraIndex].clientId.has_value();
                    }
                    streaming.store(true);
                }
                std::cout << "Streaming started" << std::endl;
            }
            return true;
        }

        void onDisconnected(WebSocketServer::ClientId clientId) {
            const auto assignedCamera = session.cameraForClient(clientId);
            {
                std::lock_guard<std::mutex> lock(pendingLock);
                if (assignedCamera) {
                    logState(clientId, *assignedCamera, pending[*assignedCamera], "disconnected", "transport closed",
                        0, -1, std::nullopt, session.phaseName());
                }
                for (uint32_t cameraIndex = 0; cameraIndex < pending.size(); ++cameraIndex) {
                    if (session.clientForCamera(cameraIndex) == clientId) {
                        { std::lock_guard<std::mutex> poseLock(cameraPoseLock); cameraPoses[cameraIndex].reset(); }
                        auto &packet = pending[cameraIndex];
                        packet.active = false;
                        packet.messages.clear();
                    }
                }
            }
            session.onDisconnected(clientId);
        }

        bool acknowledge(WebSocketServer::ClientId clientId, std::span<const std::byte> message) {
            const auto sequence = parsePacketAcknowledgment(message);
            if (!sequence) {
                return recordRejection(clientId, "malformed packet acknowledgment", message.size());
            }
            std::lock_guard<std::mutex> lock(pendingLock);
            for (uint32_t cameraIndex = 0; cameraIndex < pending.size(); ++cameraIndex) {
                if (session.clientForCamera(cameraIndex) != clientId) {
                    continue;
                }
                auto &packet = pending[cameraIndex];
                if (!packet.active || *sequence != packet.acknowledged || packet.acknowledged >= packet.sent) {
                    rememberFailure(packet, "invalid packet acknowledgment");
                    logState(clientId, cameraIndex, packet, "rejected", "invalid packet acknowledgment",
                        message.size(), -1, *sequence, session.phaseName());
                    return false;
                }
                ++packet.acknowledged;
                if (packet.acknowledged == 1) {
                    logState(clientId, cameraIndex, packet, "first-acknowledgment", "packet acknowledgment accepted",
                        message.size(), -1, *sequence, session.phaseName());
                }
                return true;
            }
            try {
                std::osyncstream(std::cerr) << "[network-s1] component=host event=rejected client=" << clientId
                    << " camera=none reason=\"packet acknowledgment has no assigned camera\"\n";
            } catch (...) {}
            return false;
        }

        void enqueue(uint32_t cameraIndex, uint32_t sequence, std::vector<std::byte> message, bool abort,
            const char *reason = nullptr) {
            std::lock_guard<std::mutex> lock(pendingLock);
            auto &packet = pending[cameraIndex];
            if (!packet.active || !isStreaming()) {
                return;
            }
            if (!abort && sequence != packet.submitted) {
                reason = "nonconsecutive packet sequence";
                abort = true;
            }
            if (!abort && packet.submitted - packet.acknowledged >= MAX_UNACKNOWLEDGED_PACKETS) {
                reason = "unacknowledged packet limit reached";
                abort = true;
            }
            if (!abort) {
                try {
                    packet.messages.push_back(std::move(message));
                    ++packet.submitted;
                } catch (const std::exception &error) {
                    std::cerr << "Camera " << cameraIndex << " packet handoff failed: " << error.what() << '\n';
                    reason = "packet handoff failed";
                    abort = true;
                }
            }
            if (abort) {
                rememberFailure(packet, reason ? reason : "packet producer aborted");
                logState(packet.clientId.value_or(0), cameraIndex, packet, "producer-abort", packet.firstFailure,
                    0, -1, sequence);
                packet.active = false;
                packet.abort = true;
                packet.messages.clear();
            }
            if (!packet.scheduled) {
                packet.scheduled = true;
                try {
                    asio::post(ioContext, [this, cameraIndex] { drain(cameraIndex); });
                } catch (...) {
                    rememberFailure(packet, "packet drain scheduling failed");
                    logState(packet.clientId.value_or(0), cameraIndex, packet, "producer-abort", packet.firstFailure,
                    0, -1, sequence);
                    packet.active = false;
                    packet.scheduled = false;
                    packet.messages.clear();
                    failed.store(true);
                }
            }
        }

        void drain(uint32_t cameraIndex) {
            std::deque<std::vector<std::byte>> messages;
            bool abort;
            {
                std::lock_guard<std::mutex> lock(pendingLock);
                auto &packet = pending[cameraIndex];
                messages.swap(packet.messages);
                abort = packet.abort;
                packet.scheduled = false;
                packet.abort = false;
            }
            const auto clientId = session.clientForCamera(cameraIndex);
            if (!clientId) {
                return;
            }
            if (abort) {
                server->disconnect(*clientId, "packet producer aborted; see host firstApplicationFailure");
                return;
            }
            for (auto &message : messages) {
                if (!wantsCamera(cameraIndex)) {
                    server->disconnect(*clientId, "camera no longer accepts packets");
                    return;
                }
                if (!server->send(*clientId, std::move(message))) {
                    server->disconnect(*clientId, "packet send rejected by transport");
                    return;
                }
                std::lock_guard<std::mutex> lock(pendingLock);
                ++pending[cameraIndex].sent;
            }
        }

        const std::chrono::steady_clock::time_point createdAt = std::chrono::steady_clock::now();
        asio::io_context ioContext;
        std::shared_ptr<WebSocketServer> server;
        NetworkSession session;
        std::mutex pendingLock;
        std::vector<PendingPacket> pending;
        std::mutex cameraPoseLock;
        std::vector<std::optional<CameraPose>> cameraPoses;
        std::atomic<bool> streaming{false};
        std::atomic<bool> failed{false};
        std::atomic<bool> stopping{false};
        uint16_t listeningPort = 0;
        std::thread ioThread;
    };

    std::unique_ptr<NetworkHost> networkHost;
}

void Boids::startNetworkHost(uint32_t cameraCount, uint32_t expectedClients, uint16_t port) {
    if (networkHost) {
        throw std::logic_error("Network host already started");
    }
    networkHost = std::make_unique<NetworkHost>(cameraCount, expectedClients, port);
}

void Boids::stopNetworkHost() { networkHost.reset(); }
bool Boids::consumeCameraPose(uint32_t cameraIndex, CameraPose &pose) {
    return networkHost && networkHost->consumeCameraPose(cameraIndex, pose);
}
bool Boids::networkHostEnabled() { return networkHost != nullptr; }
bool Boids::networkHostStreaming() { return networkHost && networkHost->isStreaming(); }
bool Boids::networkHostFailed() { return networkHost && networkHost->hasFailed(); }
bool Boids::networkHostWantsCamera(uint32_t cameraIndex) {
    return networkHost && networkHost->wantsCamera(cameraIndex);
}
uint16_t Boids::networkHostPort() {
    if (!networkHost) {
        throw std::logic_error("Network host not started");
    }
    return networkHost->port();
}

void Boids::submitNetworkPacket(uint32_t cameraIndex, uint32_t sequence, const PacketCameraData &camera,
    std::span<const std::byte> updateBytes, std::span<const std::byte> newBytes) {
    if (networkHost) {
        networkHost->submit(cameraIndex, sequence, camera, updateBytes, newBytes);
    }
}
