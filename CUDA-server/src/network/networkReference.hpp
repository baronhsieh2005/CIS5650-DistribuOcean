#pragma once

#include "packetWire.hpp"
#include <glm/glm.hpp>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace Boids {
    struct NetworkReferenceRequest {
        std::filesystem::path file;
        uint32_t cameraIndex;
        uint32_t sequence;
    };

    inline uint32_t referenceNumber(const char *value) {
        if (!value) throw std::invalid_argument("Missing reference camera or sequence");
        const std::string_view text(value);
        uint32_t number = 0;
        const auto result = std::from_chars(text.data(), text.data() + text.size(), number);
        if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
            number == UINT32_MAX) throw std::invalid_argument("Invalid reference camera or sequence");
        return number;
    }

    inline std::optional<NetworkReferenceRequest> networkReferenceRequest() {
        const char *path = std::getenv("DISTRIBUOCEAN_REFERENCE_FILE");
        if (!path || !*path) return std::nullopt;
        NetworkReferenceRequest request{path,
            referenceNumber(std::getenv("DISTRIBUOCEAN_REFERENCE_CAMERA")),
            referenceNumber(std::getenv("DISTRIBUOCEAN_REFERENCE_SEQUENCE"))};
        if (std::filesystem::exists(request.file)) throw std::runtime_error("Reference file already exists");
        return request;
    }

    struct NetworkReferenceRow {
        uint32_t slot;
        uint32_t boidId;
        glm::vec3 truth;
        glm::vec3 estimate;
    };

    inline bool finiteReferencePosition(const glm::vec3 &p) {
        return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
    }

    inline std::vector<NetworkReferenceRow> buildNetworkReferenceRows(uint32_t sequence,
        std::span<const glm::vec3> positions, std::span<const uint32_t> stableIds,
        std::span<const uint32_t> selected, std::span<const uint32_t> epochs,
        std::span<const uint32_t> slotIds, std::span<const glm::vec3> estimates) {
        if (epochs.size() != slotIds.size() || epochs.size() != estimates.size() ||
            (!stableIds.empty() && stableIds.size() != positions.size())) {
            throw std::invalid_argument("Inconsistent reference buffer sizes");
        }
        std::vector<uint32_t> selectedById(positions.size(), UINT32_MAX);
        for (uint32_t index : selected) {
            if (index >= positions.size()) throw std::range_error("Selected index out of range");
            const uint32_t id = stableIds.empty() ? index : stableIds[index];
            if (id >= positions.size() || selectedById[id] != UINT32_MAX) {
                throw std::range_error("Invalid or duplicate selected boid ID");
            }
            selectedById[id] = index;
        }
        std::vector<NetworkReferenceRow> rows;
        rows.reserve(selected.size());
        for (uint32_t slot = 0; slot < epochs.size(); ++slot) {
            if (epochs[slot] != sequence) continue;
            const uint32_t id = slotIds[slot];
            if (id >= positions.size() || selectedById[id] == UINT32_MAX) {
                throw std::range_error("Active slot has no unique selected boid");
            }
            const auto &truth = positions[selectedById[id]];
            const auto &estimate = estimates[slot];
            if (!finiteReferencePosition(truth) || !finiteReferencePosition(estimate)) {
                throw std::range_error("Nonfinite reference position");
            }
            rows.push_back({slot, id, truth, estimate});
            selectedById[id] = UINT32_MAX;
        }
        if (rows.size() != selected.size()) throw std::range_error("Selected and active counts differ");
        return rows;
    }

    inline void writeNetworkReference(const NetworkReferenceRequest &request, uint32_t slotCapacity,
        const glm::mat4 &projection, std::span<const std::byte> wire,
        std::span<const NetworkReferenceRow> rows) {
        if (std::filesystem::exists(request.file)) throw std::runtime_error("Reference file already exists");
        for (int column = 0; column < 4; ++column) {
            for (int row = 0; row < 4; ++row) {
                if (!std::isfinite(projection[column][row])) throw std::range_error("Nonfinite reference matrix");
            }
        }
        const auto temporary = std::filesystem::path(request.file.string() + ".tmp");
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        output.imbue(std::locale::classic());
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output << std::setprecision(std::numeric_limits<float>::max_digits10);
        output << "{\"version\":1,\"cameraIndex\":" << request.cameraIndex
            << ",\"sequence\":" << request.sequence << ",\"slotCapacity\":" << slotCapacity
            << ",\"wireHex\":\"";
        constexpr char digits[] = "0123456789abcdef";
        for (std::byte byte : wire) {
            const auto value = std::to_integer<unsigned int>(byte);
            output << digits[value >> 4] << digits[value & 15];
        }
        output << "\",\"projection\":[";
        for (int i = 0; i < 16; ++i) {
            if (i) output << ',';
            output << projection[i / 4][i % 4];
        }
        output << "],\"rows\":[";
        bool first = true;
        for (const auto &row : rows) {
            if (!first) output << ',';
            first = false;
            output << '[' << row.slot << ',' << row.boidId << ','
                << row.truth.x << ',' << row.truth.y << ',' << row.truth.z << ','
                << row.estimate.x << ',' << row.estimate.y << ',' << row.estimate.z << ']';
        }
        output << "]}\n";
        output.close();
        std::filesystem::rename(temporary, request.file);
    }
}
