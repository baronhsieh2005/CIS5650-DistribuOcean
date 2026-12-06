#pragma once

#include "packetWire.hpp"
#include "../config.h"

#include <glm/glm.hpp>

namespace Boids {
    inline PacketCameraData makePacketCameraData(const glm::vec3 &position, const glm::mat4 &projView) {
        const glm::mat4 inverseProjView = glm::inverse(projView);
        PacketCameraData camera{};
        camera.position = {position.x, position.y, position.z};
        for (int column = 0; column < 4; ++column) {
            for (int row = 0; row < 4; ++row) {
                camera.inverseProjView[column * 4 + row] = inverseProjView[column][row];
            }
        }
        camera.maxDepth = networkPositionDepthMaxDistance;
        return camera;
    }
}
