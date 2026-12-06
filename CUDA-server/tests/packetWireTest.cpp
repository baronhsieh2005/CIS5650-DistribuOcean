#include "../src/network/packetWire.hpp"
#include "../src/config.h"

#include <array>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
    void require(bool condition, const char *message) {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

    template<typename Function>
    void expectInvalid(Function function) {
        try {
            function();
        } catch (const std::invalid_argument &) {
            return;
        }
        throw std::runtime_error("Expected invalid_argument");
    }

    void writeFixture(const std::string &path, const std::vector<std::byte> &message) {
        std::ofstream output(path, std::ios::binary);
        output.write(reinterpret_cast<const char *>(message.data()),
            static_cast<std::streamsize>(message.size()));
        require(static_cast<bool>(output), "Failed to write fixture");
    }
}

int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected output directory as the only argument");
        const std::string directory = argv[1];
        const Boids::PacketCameraData camera = {
            {1.25f, -2.5f, 3.75f},
            {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f,
             9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f},
            networkPositionDepthMaxDistance,
        };
        std::array<uint8_t, 6> updates = {0x00, 0x04, 0x00, 0xfe, 0x00, 0x01};
        const std::array<uint8_t, 12> newBoids = {
            0x00, 0x00, 0x80, 0x40, 0x34, 0x12,
            0x01, 0x80, 0x55, 0xaa, 0x78, 0x56,
        };

        const auto message = Boids::serializeNetworkPacket(0x01020304, camera,
            std::as_bytes(std::span(updates)), std::as_bytes(std::span(newBoids)));
        require(message.size() == 110, "Unexpected message size");
        require(message[0] == std::byte{0x04} && message[3] == std::byte{0x01}, "Wrong byte order");
        updates.fill(0xff);
        require(message[92] == std::byte{0x00} && message[93] == std::byte{0x04},
            "Message did not retain its own payload");
        writeFixture(directory + "/packet.bin", message);

        const auto empty = Boids::serializeNetworkPacket(0, camera, {}, {});
        require(empty.size() == 92, "Unexpected empty message size");
        writeFixture(directory + "/empty.bin", empty);

        const std::vector<std::byte> full(MAX_BOIDS_PER_PHONE * 6, std::byte{0xff});
        const auto maximum = Boids::serializeNetworkPacket(1, camera, full, full);
        require(maximum.size() == 92 + 2 * full.size(), "Unexpected maximum message size");
        writeFixture(directory + "/maximum.bin", maximum);

        const std::array<std::byte, 5> invalidLength{};
        expectInvalid([&] { Boids::serializeNetworkPacket(0, camera, invalidLength, {}); });
        expectInvalid([&] { Boids::serializeNetworkPacket(0, camera, {}, invalidLength); });
        const std::vector<std::byte> tooLarge(full.size() + 6);
        expectInvalid([&] { Boids::serializeNetworkPacket(0, camera, tooLarge, {}); });
        expectInvalid([&] { Boids::serializeNetworkPacket(0, camera, {}, tooLarge); });

        auto invalidCamera = camera;
        invalidCamera.maxDepth = 0;
        expectInvalid([&] { Boids::serializeNetworkPacket(0, invalidCamera, {}, {}); });
        invalidCamera = camera;
        invalidCamera.position[0] = std::numeric_limits<float>::infinity();
        expectInvalid([&] { Boids::serializeNetworkPacket(0, invalidCamera, {}, {}); });
        invalidCamera = camera;
        invalidCamera.inverseProjView[8] = std::numeric_limits<float>::quiet_NaN();
        expectInvalid([&] { Boids::serializeNetworkPacket(0, invalidCamera, {}, {}); });

        std::cout << "C++ packet wire tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
