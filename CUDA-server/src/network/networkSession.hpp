#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace Boids {
    std::optional<uint32_t> parsePacketAcknowledgment(std::span<const std::byte> message);

    class NetworkSession {
    public:
        using ClientId = uint64_t;
        using SendCallback = std::function<bool(ClientId, std::vector<std::byte>)>;
        using DisconnectCallback = std::function<void(ClientId)>;

        NetworkSession(uint32_t cameraCount, uint32_t expectedClients, uint32_t slotCapacity,
            SendCallback send, DisconnectCallback disconnect);

        void onConnected(ClientId clientId);
        void onDisconnected(ClientId clientId);
        bool onMessage(ClientId clientId, std::span<const std::byte> message);
        bool allReady() const;
        bool tryStart();
        bool isStreaming() const;
        std::optional<ClientId> clientForCamera(uint32_t cameraIndex) const;

    private:
        enum class Phase { Collecting, Starting, Streaming, Failed };

        struct Participant {
            std::optional<ClientId> clientId;
            bool ready = false;
        };

        void failStart();

        std::vector<Participant> participants;
        const uint32_t slotCapacity;
        SendCallback send;
        DisconnectCallback disconnect;
        Phase phase = Phase::Collecting;
    };
}
