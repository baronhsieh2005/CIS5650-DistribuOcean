#include "networkHost.hpp"
#include "networkSession.hpp"
#include "webSocketServer.hpp"
#include "../config.h"

#include <boost/asio/post.hpp>
#include <atomic>
#include <bit>
#include <cmath>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace asio = boost::asio;
using asio::ip::tcp;
using namespace Boids;

namespace {
    constexpr std::size_t MAX_UNACKNOWLEDGED_PACKETS = 4;
    constexpr std::size_t MAX_QUEUED_MESSAGES = MAX_UNACKNOWLEDGED_PACKETS + 1;
    constexpr std::size_t MAX_MESSAGE_BYTES = NETWORK_PACKET_HEADER_BYTES + 2 * MAX_BOIDS_PER_PHONE * 6;

    class NetworkHost {
    public:
        NetworkHost(uint32_t cameraCount, uint32_t expectedClients, uint16_t port)
            : session(cameraCount, expectedClients, MAX_BOIDS_PER_PHONE,
                [this](auto clientId, auto message) { return server->send(clientId, std::move(message)); },
                [this](auto clientId) { server->disconnect(clientId); }),
            pending(expectedClients), cameraPoses(expectedClients) {
            server = std::make_shared<WebSocketServer>(ioContext,
                tcp::endpoint(asio::ip::address_v4::loopback(), port),
                MAX_QUEUED_MESSAGES, MAX_MESSAGE_BYTES,
                [this](auto clientId) {
                    session.onConnected(clientId);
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
                enqueue(cameraIndex, sequence, {}, true);
                return;
            }
            enqueue(cameraIndex, sequence, std::move(message), false);
        }

    private:
        static bool hasControlType(std::span<const std::byte> message, unsigned char type) {
            return message.size() >= 4 && message[0] == std::byte{0x44} &&
                message[1] == std::byte{0x4f} && message[2] == std::byte{1} &&
                message[3] == static_cast<std::byte>(type);
        }
        static bool isAck(std::span<const std::byte> message) { return hasControlType(message, 4); }
        static bool isCamPose(std::span<const std::byte> message) { return hasControlType(message, 5); }

        bool receiveCameraPose(WebSocketServer::ClientId clientId, std::span<const std::byte> message) {
            if (message.size() != 32) return false;
            float values[7];
            for (unsigned i = 0; i < 7; ++i) {
                uint32_t bits = 0;
                for (unsigned j = 0; j < 4; ++j)
                    bits |= std::to_integer<uint32_t>(message[4 + i * 4 + j]) << (8 * j);
                values[i] = std::bit_cast<float>(bits);
                if (!std::isfinite(values[i])) return false;
            }
            glm::quat rotation(values[6], values[3], values[4], values[5]);
            const float norm = glm::dot(rotation, rotation);
            if (!std::isfinite(norm) || norm < 0.000001f) return false;
            CameraPose pose{glm::vec3(values[0], values[1], values[2]), glm::normalize(rotation)};
            for (uint32_t i = 0; i < cameraPoses.size(); ++i) {
                if (session.clientForCamera(i) == clientId) {
                    std::lock_guard<std::mutex> lock(cameraPoseLock);
                    cameraPoses[i] = pose;
                    return true;
                }
            }
            return false;
        }
        struct PendingPacket {
            std::deque<std::vector<std::byte>> messages;
            uint64_t submitted = 0;
            uint64_t sent = 0;
            uint64_t acknowledged = 0;
            bool active = false;
            bool scheduled = false;
            bool abort = false;
        };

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
                        pending[cameraIndex].active = session.clientForCamera(cameraIndex).has_value();
                    }
                    streaming.store(true);
                }
                std::cout << "Streaming started" << std::endl;
            }
            return true;
        }

        void onDisconnected(WebSocketServer::ClientId clientId) {
            {
                std::lock_guard<std::mutex> lock(pendingLock);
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
                return false;
            }
            std::lock_guard<std::mutex> lock(pendingLock);
            for (uint32_t cameraIndex = 0; cameraIndex < pending.size(); ++cameraIndex) {
                if (session.clientForCamera(cameraIndex) != clientId) {
                    continue;
                }
                auto &packet = pending[cameraIndex];
                if (!packet.active || *sequence != packet.acknowledged || packet.acknowledged >= packet.sent) {
                    std::cerr << "Camera " << cameraIndex << " invalid packet acknowledgment\n";
                    return false;
                }
                ++packet.acknowledged;
                return true;
            }
            return false;
        }

        void enqueue(uint32_t cameraIndex, uint32_t sequence, std::vector<std::byte> message, bool abort) {
            std::lock_guard<std::mutex> lock(pendingLock);
            auto &packet = pending[cameraIndex];
            if (!packet.active || !isStreaming()) {
                return;
            }
            if (!abort && sequence != packet.submitted) {
                std::cerr << "Camera " << cameraIndex << " nonconsecutive packet sequence\n";
                abort = true;
            }
            if (!abort && packet.submitted - packet.acknowledged >= MAX_UNACKNOWLEDGED_PACKETS) {
                std::cerr << "Camera " << cameraIndex << " unacknowledged packet limit reached\n";
                abort = true;
            }
            if (!abort) {
                try {
                    packet.messages.push_back(std::move(message));
                    ++packet.submitted;
                } catch (const std::exception &error) {
                    std::cerr << "Camera " << cameraIndex << " packet handoff failed: " << error.what() << '\n';
                    abort = true;
                }
            }
            if (abort) {
                packet.active = false;
                packet.abort = true;
                packet.messages.clear();
            }
            if (!packet.scheduled) {
                packet.scheduled = true;
                try {
                    asio::post(ioContext, [this, cameraIndex] { drain(cameraIndex); });
                } catch (...) {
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
                server->disconnect(*clientId);
                return;
            }
            for (auto &message : messages) {
                if (!wantsCamera(cameraIndex)) {
                    server->disconnect(*clientId);
                    return;
                }
                if (!server->send(*clientId, std::move(message))) {
                    server->disconnect(*clientId);
                    return;
                }
                std::lock_guard<std::mutex> lock(pendingLock);
                ++pending[cameraIndex].sent;
            }
        }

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
