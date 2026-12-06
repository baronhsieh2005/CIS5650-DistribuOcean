#include "packetWire.hpp"
#include "../config.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
    constexpr std::size_t PACKED_BOID_BYTES = 6;
    constexpr std::size_t MAX_PAYLOAD_BYTES = MAX_BOIDS_PER_PHONE * PACKED_BOID_BYTES;

    static_assert(std::endian::native == std::endian::little);
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

    void appendUint32(std::vector<std::byte> &message, uint32_t value) {
        for (unsigned int shift = 0; shift < 32; shift += 8) {
            message.push_back(static_cast<std::byte>((value >> shift) & 0xffu));
        }
    }

    void appendFloat32(std::vector<std::byte> &message, float value) {
        appendUint32(message, std::bit_cast<uint32_t>(value));
    }

    bool validPayload(std::span<const std::byte> bytes) {
        return bytes.size() <= MAX_PAYLOAD_BYTES && bytes.size() % PACKED_BOID_BYTES == 0;
    }
}

std::vector<std::byte> Boids::serializeNetworkPacket(uint32_t sequence, const PacketCameraData &camera,
    std::span<const std::byte> updateBytes, std::span<const std::byte> newBytes) {
    if (!validPayload(updateBytes) || !validPayload(newBytes)) {
        throw std::invalid_argument("Invalid network packet payload length");
    }

    const auto finite = [](float value) { return std::isfinite(value); };
    if (!std::all_of(camera.position.begin(), camera.position.end(), finite) ||
        !std::all_of(camera.inverseProjView.begin(), camera.inverseProjView.end(), finite) ||
        !std::isfinite(camera.maxDepth) || camera.maxDepth <= 0.0f) {
        throw std::invalid_argument("Invalid network packet camera data");
    }

    std::vector<std::byte> message;
    message.reserve(NETWORK_PACKET_HEADER_BYTES + updateBytes.size() + newBytes.size());
    appendUint32(message, sequence);
    appendUint32(message, static_cast<uint32_t>(updateBytes.size()));
    appendUint32(message, static_cast<uint32_t>(newBytes.size()));
    for (float component : camera.position) {
        appendFloat32(message, component);
    }
    for (float component : camera.inverseProjView) {
        appendFloat32(message, component);
    }
    appendFloat32(message, camera.maxDepth);

    if (!updateBytes.empty()) {
        message.insert(message.end(), updateBytes.begin(), updateBytes.end());
    }
    if (!newBytes.empty()) {
        message.insert(message.end(), newBytes.begin(), newBytes.end());
    }
    return message;
}
