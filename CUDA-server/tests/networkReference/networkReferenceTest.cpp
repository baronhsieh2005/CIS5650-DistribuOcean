#include "../../src/network/networkReference.hpp"
#include <cassert>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    const std::vector<glm::vec3> positions{{0, 0, 0}, {0.25f, 0, 0}, {0, 0.5f, 0}};
    const std::vector<uint32_t> selected{2, 0}, epochs{7, UINT32_MAX, 7}, slots{0, UINT32_MAX, 2};
    const std::vector<glm::vec3> estimates{{0.01f, 0, 0}, {}, {0, 0.51f, 0}};
    const auto rows = Boids::buildNetworkReferenceRows(7, positions, {}, selected, epochs, slots, estimates);
    assert(rows.size() == 2 && rows[0].slot == 0 && rows[1].slot == 2 && rows[1].truth.y == 0.5f);
    const std::vector<uint32_t> ids{2, 1, 0};
    const auto gridRows = Boids::buildNetworkReferenceRows(7, positions, ids, selected, epochs, slots, estimates);
    assert(gridRows[0].truth.y == 0.5f && gridRows[1].truth.y == 0.0f);
    bool rejected = false;
    try {
        const std::vector<uint32_t> duplicate{2, 2};
        Boids::buildNetworkReferenceRows(7, positions, {}, duplicate, epochs, slots, estimates);
    } catch (const std::range_error &) { rejected = true; }
    assert(rejected);
    rejected = false;
    try {
        const std::vector<uint32_t> missing{2};
        Boids::buildNetworkReferenceRows(7, positions, {}, missing, epochs, slots, estimates);
    } catch (const std::range_error &) { rejected = true; }
    assert(rejected);
    Boids::PacketCameraData camera{{0, 0, 0}, {}, 936};
    for (int i = 0; i < 16; i += 5) camera.inverseProjView[i] = 1;
    std::vector<std::byte> updates(18);
    for (int i = 6; i < 12; ++i) updates[i] = std::byte{0xff};
    const auto wire = Boids::serializeNetworkPacket(7, camera, updates, {});
    Boids::writeNetworkReference({argv[1], 0, 7}, 3, glm::mat4(1.0f), wire, rows);
    std::cout << "Reference mapping and writer tests passed\n";
}
