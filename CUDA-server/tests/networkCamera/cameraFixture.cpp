#include "../../src/camera.hpp"
#include "../../src/network/networkPacketCamera.hpp"
#include "../../src/network/packetWire.hpp"

#include <array>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>

int main() {
    std::mt19937 random(VIRTUAL_CAMERA_RANDOM_SEED);
    std::uniform_real_distribution<float> angle(0.0f, 6.28318530718f);
    std::uniform_real_distribution<float> polar(0.05f, 3.09159265359f);
    std::uniform_real_distribution<float> coordinate(-120.0f, 120.0f);
    const std::array<float, 3> aspects{1280.0f / 720.0f, 1.0f, 9.0f / 16.0f};
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10) << "[\n";
    for (uint32_t i = 0; i < 100; ++i) {
        const float phi = angle(random);
        const float theta = polar(random);
        const float x = coordinate(random);
        const float y = coordinate(random);
        const float z = coordinate(random);
        const float aspect = aspects[i % aspects.size()];
        Camera camera(phi, theta, 1.0f, glm::vec3(x, y, z));
        camera.update(aspect);
        const auto &matrix = camera.getProjMat();
        const auto metadata = Boids::makePacketCameraData(camera.getPosition(), matrix);
        const auto bytes = Boids::serializeNetworkPacket(i, metadata, {}, {});
        const auto forward = camera.getForward();
        const auto right = glm::normalize(glm::cross(forward, glm::vec3(0.0f, 0.0f, 1.0f)));
        const auto up = glm::normalize(glm::cross(right, forward));
        if (i != 0) std::cout << ",\n";
        std::cout << "  {\"aspect\":" << aspect << ",\"matrix\":[";
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                if (c != 0 || r != 0) std::cout << ',';
                std::cout << matrix[c][r];
            }
        }
        std::cout << "],\"right\":[" << right.x << ',' << right.y << ',' << right.z
            << "],\"up\":[" << up.x << ',' << up.y << ',' << up.z
            << "],\"forward\":[" << forward.x << ',' << forward.y << ',' << forward.z
            << "],\"wire\":\"";
        for (const auto byte : bytes) {
            std::cout << std::hex << std::setw(2) << std::setfill('0') << std::to_integer<unsigned int>(byte);
        }
        std::cout << std::dec << "\"}";
    }
    std::cout << "\n]\n";
}
