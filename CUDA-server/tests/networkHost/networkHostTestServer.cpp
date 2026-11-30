#include "../../src/network/networkHost.hpp"
#include "../../src/network/networkPacketCamera.hpp"
#include "../../src/camera.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace Boids;
using namespace std::chrono_literals;

namespace {
    static_assert(std::atomic<bool>::is_always_lock_free);
    std::atomic<bool> stopRequested{false};

    void requestStop(int) { stopRequested.store(true); }

    PacketCameraData makeCamera(uint32_t index) {
        Camera camera(0.7f, 1.2f, 10.0f, glm::vec3(static_cast<float>(index), 2.0f, 3.0f));
        camera.update(1280.0f / 720.0f);
        const auto data = makePacketCameraData(camera.getPosition(), camera.getProjMat());
        glm::mat4 inverse(0.0f);
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                inverse[c][r] = data.inverseProjView[c * 4 + r];
            }
        }
        const glm::mat4 product = camera.getProjMat() * inverse;
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                if (std::abs(product[c][r] - (c == r ? 1.0f : 0.0f)) > 0.001f) {
                    throw std::runtime_error("Incorrect inverse projection-view layout");
                }
            }
        }
        if (data.maxDepth != networkPositionDepthMaxDistance || data.position[0] != camera.getPosition().x) {
            throw std::runtime_error("Incorrect camera metadata");
        }
        return data;
    }

    void produce(uint32_t index, uint32_t sequence, PacketCameraData camera, const std::string &mode) {
        if (mode == "invalid" && index == 0 && sequence == 2) {
            camera.maxDepth = 0.0f;
        }
        const std::vector<std::byte> freeSlot(6, std::byte{0xff});
        const std::vector<std::byte> delta{std::byte{0}, std::byte{4}, std::byte{0},
            std::byte{0xfe}, std::byte{0}, std::byte{1}};
        const std::vector<std::byte> newBoid{std::byte{0}, std::byte{0}, std::byte{128},
            std::byte{128}, std::byte{52}, std::byte{18}};
        const uint32_t wireSequence = mode == "gap" && index == 0 && sequence == 2 ? 3 : sequence;
        submitNetworkPacket(index, wireSequence, camera, sequence == 0 ? freeSlot : delta,
            sequence == 0 ? std::span<const std::byte>(newBoid) : std::span<const std::byte>());
        if (mode == "burst" && index == 0 && sequence == 2) {
            const std::vector<std::byte> large(MAX_BOIDS_PER_PHONE * 6, std::byte{0});
            for (uint32_t i = 3; i < 500 && networkHostWantsCamera(index); ++i) {
                submitNetworkPacket(index, i, camera, large, large);
            }
        }
    }
}

int main(int argc, char **argv) {
    try {
        if (argc != 4) throw std::invalid_argument("Usage: networkHostTestServer <port> <clients> <normal|invalid|burst|gap>");
        const auto port = std::stoul(argv[1]);
        const auto count = std::stoul(argv[2]);
        const std::string mode = argv[3];
        if (port > 65535 || count == 0 || count > NUM_VIRTUAL_CAMERAS ||
            (mode != "normal" && mode != "invalid" && mode != "burst" && mode != "gap")) {
            throw std::invalid_argument("Invalid test arguments");
        }
        std::vector<PacketCameraData> cameras;
        for (uint32_t index = 0; index < count; ++index) cameras.push_back(makeCamera(index));
        std::signal(SIGINT, requestStop);
        std::signal(SIGTERM, requestStop);
        startNetworkHost(NUM_VIRTUAL_CAMERAS, static_cast<uint32_t>(count), static_cast<uint16_t>(port));
        std::cout << "Listening on 127.0.0.1:" << networkHostPort() << std::endl;
        uint32_t sequence = 0;
        while (!stopRequested.load() && !networkHostFailed()) {
            if (networkHostStreaming()) {
                std::vector<std::thread> producers;
                for (uint32_t index = 0; index < count; ++index) {
                    if (networkHostWantsCamera(index)) {
                        producers.emplace_back(produce, index, sequence, cameras[index], std::cref(mode));
                    }
                }
                for (auto &producer : producers) producer.join();
                ++sequence;
            }
            std::this_thread::sleep_for(50ms);
        }
        const bool failed = networkHostFailed();
        stopNetworkHost();
        return failed ? 1 : 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        stopNetworkHost();
        return 1;
    }
}
