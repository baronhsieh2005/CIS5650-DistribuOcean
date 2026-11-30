#include "networkSession.hpp"
#include "../config.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace {
    constexpr std::array<std::byte, 3> CONTROL_PREFIX{
        std::byte{0x44}, std::byte{0x4f}, std::byte{1}
    };
    constexpr std::byte ASSIGNMENT{1};
    constexpr std::byte READY{2};
    constexpr std::byte START{3};
    constexpr std::byte ACK{4};

    std::vector<std::byte> controlMessage(std::byte type) {
        return {CONTROL_PREFIX[0], CONTROL_PREFIX[1], CONTROL_PREFIX[2], type};
    }

    void appendUint32(std::vector<std::byte> &message, uint32_t value) {
        for (unsigned int shift = 0; shift < 32; shift += 8) {
            message.push_back(static_cast<std::byte>((value >> shift) & 0xffu));
        }
    }

    std::vector<std::byte> assignmentMessage(uint32_t cameraIndex, uint32_t slotCapacity,
        uint32_t expectedClients) {
        auto message = controlMessage(ASSIGNMENT);
        appendUint32(message, cameraIndex);
        appendUint32(message, slotCapacity);
        appendUint32(message, expectedClients);
        return message;
    }

    bool isReadyMessage(std::span<const std::byte> message) {
        return message.size() == 4 &&
            std::equal(CONTROL_PREFIX.begin(), CONTROL_PREFIX.end(), message.begin()) &&
            message[3] == READY;
    }
}

std::optional<uint32_t> Boids::parsePacketAcknowledgment(std::span<const std::byte> message) {
    if (message.size() != 8 ||
        !std::equal(CONTROL_PREFIX.begin(), CONTROL_PREFIX.end(), message.begin()) || message[3] != ACK) {
        return std::nullopt;
    }
    uint32_t sequence = 0;
    for (unsigned int i = 0; i < 4; ++i) {
        sequence |= std::to_integer<uint32_t>(message[4 + i]) << (8 * i);
    }
    return sequence;
}

Boids::NetworkSession::NetworkSession(uint32_t cameraCount, uint32_t expectedClients,
    uint32_t slotCapacity, SendCallback send, DisconnectCallback disconnect)
    : slotCapacity(slotCapacity), send(std::move(send)), disconnect(std::move(disconnect)) {
    if (expectedClients == 0 || expectedClients > cameraCount ||
        slotCapacity == 0 || slotCapacity > NEW_BOID_SLOT_MASK || !this->send || !this->disconnect) {
        throw std::invalid_argument("Invalid network session configuration");
    }
    participants.resize(expectedClients);
}

void Boids::NetworkSession::onConnected(ClientId clientId) {
    if (phase != Phase::Collecting) {
        disconnect(clientId);
        return;
    }
    for (const auto &participant : participants) {
        if (participant.clientId == clientId) {
            return;
        }
    }
    for (uint32_t cameraIndex = 0; cameraIndex < participants.size(); ++cameraIndex) {
        auto &participant = participants[cameraIndex];
        if (!participant.clientId) {
            participant.clientId = clientId;
            if (!send(clientId, assignmentMessage(cameraIndex, slotCapacity,
                static_cast<uint32_t>(participants.size())))) {
                onDisconnected(clientId);
                disconnect(clientId);
            }
            return;
        }
    }
    disconnect(clientId);
}

void Boids::NetworkSession::onDisconnected(ClientId clientId) {
    for (auto &participant : participants) {
        if (participant.clientId == clientId) {
            participant = {};
            return;
        }
    }
}

bool Boids::NetworkSession::onMessage(ClientId clientId, std::span<const std::byte> message) {
    if (phase != Phase::Collecting || !isReadyMessage(message)) {
        return false;
    }
    for (auto &participant : participants) {
        if (participant.clientId == clientId) {
            participant.ready = true;
            return true;
        }
    }
    return false;
}

bool Boids::NetworkSession::allReady() const {
    return phase == Phase::Collecting &&
        std::all_of(participants.begin(), participants.end(), [](const Participant &participant) {
            return participant.clientId.has_value() && participant.ready;
        });
}

bool Boids::NetworkSession::tryStart() {
    if (!allReady()) {
        return false;
    }
    phase = Phase::Starting;
    for (const auto &participant : participants) {
        if (!participant.clientId || !send(*participant.clientId, controlMessage(START))) {
            failStart();
            return false;
        }
    }
    if (std::any_of(participants.begin(), participants.end(), [](const Participant &participant) {
        return !participant.clientId.has_value();
    })) {
        failStart();
        return false;
    }
    phase = Phase::Streaming;
    return true;
}

bool Boids::NetworkSession::isStreaming() const {
    return phase == Phase::Streaming;
}

std::optional<Boids::NetworkSession::ClientId> Boids::NetworkSession::clientForCamera(uint32_t cameraIndex) const {
    if (!isStreaming() || cameraIndex >= participants.size()) {
        return std::nullopt;
    }
    return participants[cameraIndex].clientId;
}

void Boids::NetworkSession::failStart() {
    phase = Phase::Failed;
    for (auto &participant : participants) {
        const auto clientId = participant.clientId;
        participant = {};
        if (clientId) {
            disconnect(*clientId);
        }
    }
}
