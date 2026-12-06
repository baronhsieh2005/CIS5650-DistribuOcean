#pragma once

#include "packetWire.hpp"
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

namespace Boids {
    struct CameraPose { glm::vec3 position; glm::quat orientation; };
    bool consumeCameraPose(uint32_t cameraIndex, CameraPose &pose);
    void startNetworkHost(uint32_t cameraCount, uint32_t expectedClients, uint16_t port);
    void stopNetworkHost();
    bool networkHostEnabled();
    bool networkHostStreaming();
    bool networkHostFailed();
    bool networkHostWantsCamera(uint32_t cameraIndex);
    uint16_t networkHostPort();
    void submitNetworkPacket(uint32_t cameraIndex, uint32_t sequence, const PacketCameraData &camera,
        std::span<const std::byte> updateBytes, std::span<const std::byte> newBytes);
}
