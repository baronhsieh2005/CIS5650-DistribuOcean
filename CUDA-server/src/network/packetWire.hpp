#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace Boids {
    inline constexpr std::size_t NETWORK_PACKET_HEADER_BYTES = 92;

    struct PacketCameraData {
        std::array<float, 3> position;
        std::array<float, 16> inverseProjView;
        float maxDepth;
    };

    std::vector<std::byte> serializeNetworkPacket(uint32_t sequence, const PacketCameraData &camera,
        std::span<const std::byte> updateBytes, std::span<const std::byte> newBytes);
}
