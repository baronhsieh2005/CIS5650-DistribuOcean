#define GLM_FORCE_CUDA

#include <cuda.h>
#include <math_constants.h>
#include "kernel.h"
#include "compact.cuh"
#include "culling.h"
#if CULLING_TYPE == GPIC_GLINT_CULLING
#include "glint.h"
#endif
#include "utilityCore.hpp"
#if DISTRIBUOCEAN_ENABLE_NETWORK
#include "network/networkHost.hpp"
#include "network/networkPacketCamera.hpp"
#include "network/networkReference.hpp"
#endif

#include <cmath>
#include <chrono>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>


#include <glm/glm.hpp>

#ifndef imax
#define imax( a, b ) ( ((a) > (b)) ? (a) : (b) )
#endif

#ifndef imin
#define imin( a, b ) ( ((a) < (b)) ? (a) : (b) )
#endif

#define checkCUDAErrorWithLine(msg) checkCUDAError(msg, __LINE__)

cudaStream_t network_stream = nullptr;

void checkCUDAError(const char *msg, int line);
extern int numObjects;
extern uint32_t *dev_boidIds_snapshot;
extern glm::vec3 *dev_pos_snapshot;
extern cudaEvent_t simulationSnapshotReadyEvent;

Boids::CameraCullData *dev_networkCameras;
uint32_t *dev_cellCameraMasks = nullptr;
uint32_t **dev_phoneSelectedBoidIndices;
int32_t *dev_phoneVisibleCounts;
uint32_t networkPhoneCount = 0;
uint32_t networkInitializationCount = 0;
std::vector<uint32_t *> hostPhoneSelectedBoidIndices;

int **dev_boidSlotInPacketByPhone;
glm::vec3 **dev_clientPositionsByPhone;
Boids::UpdateBoidData **dev_boidUpdatePackets;
Boids::NewBoidData **dev_boidNewPackets;
uint32_t **dev_packetEpochsByPhone;
uint32_t **dev_boidIdBySlotInPacket;
uint8_t **dev_freeSlotFlagsByPhone;
uint8_t **dev_newBoidFlagsByPhone;
uint32_t **dev_freeSlotsByPhone;
uint32_t **dev_newRanksByPhone;
uint32_t *dev_phoneFreeCounts;
uint32_t *dev_phoneNewCounts;
uint32_t *dev_phoneUpdatePayloadLengths;
uint32_t *dev_phoneNewPayloadLengths;
static_assert(MAX_BOIDS_PER_PHONE <= 256 * 256,
  "Batched compaction requires at most 256 block totals per list");
uint8_t **dev_compactionMap = nullptr;
uint32_t **dev_compactionOutput = nullptr;
uint32_t **dev_compactionSizeOut = nullptr;
uint32_t *dev_compactionScan = nullptr;
uint32_t *dev_compactionBlockSums = nullptr;
uint32_t *dev_compactionBlockOffsets = nullptr;

void releaseCompactionBuffers() {
  cudaFree(dev_compactionMap);
  cudaFree(dev_compactionOutput);
  cudaFree(dev_compactionSizeOut);
  cudaFree(dev_compactionScan);
  cudaFree(dev_compactionBlockSums);
  cudaFree(dev_compactionBlockOffsets);
  dev_compactionMap = nullptr;
  dev_compactionOutput = nullptr;
  dev_compactionSizeOut = nullptr;
  dev_compactionScan = nullptr;
  dev_compactionBlockSums = nullptr;
  dev_compactionBlockOffsets = nullptr;
}
uint32_t networkEpoch = 0;
std::vector<int *> hostBoidSlotInPacketByPhone;
std::vector<glm::vec3 *> hostClientPositionsByPhone;
std::vector<Boids::UpdateBoidData *> hostBoidUpdatePackets;
std::vector<Boids::NewBoidData *> hostBoidNewPackets;
std::vector<uint32_t *> hostPacketEpochsByPhone;
std::vector<uint32_t *> hostBoidIdBySlotInPacket;
std::vector<uint8_t *> hostFreeSlotFlagsByPhone;
std::vector<uint8_t *> hostNewBoidFlagsByPhone;
std::vector<uint32_t *> hostFreeSlotsByPhone;
std::vector<uint32_t *> hostNewRanksByPhone;

std::vector<std::unique_ptr<std::binary_semaphore>> phone_packet_ready_semaphore;
std::vector<std::thread> phone_packet_send_threads;
std::atomic<bool> stop_phone_packet_send_loop{false};
Boids::UpdateBoidData **host_phone_update_packets = nullptr;
Boids::NewBoidData **host_phone_new_packets = nullptr;
uint32_t *host_phone_update_payload_lengths = nullptr;
uint32_t *host_phone_new_payload_lengths = nullptr;
cudaEvent_t phone_packet_sizes_ready_event = nullptr;
cudaEvent_t phone_packet_payloads_ready_event = nullptr;

std::vector<Boids::CameraCullData> queuedNetworkCameras;
std::unique_ptr<bool[]> queuedNetworkCameraChanged;
uint32_t queuedNetworkPhoneCount = 0;
#if DISTRIBUOCEAN_ENABLE_NETWORK
std::vector<Boids::CameraCullData> hostPacketCameras;
uint32_t hostPacketSequence = 0;
#endif

#if DEBUG_NETWORK_PIPELINE_TIMINGS
enum NetworkTimingEvent {
  NETWORK_TIMING_START,
  NETWORK_TIMING_REGISTER,
  NETWORK_TIMING_CULL,
  NETWORK_TIMING_VISIBLE_COUNT,
  NETWORK_TIMING_BUILD_EXISTING,
  NETWORK_TIMING_CLEAR_SLOTS,
  NETWORK_TIMING_COMPACT,
  NETWORK_TIMING_ASSIGN_NEW,
  NETWORK_TIMING_LENGTHS,
  NETWORK_TIMING_COUNT,
};
cudaEvent_t networkTimingEvents[NETWORK_TIMING_COUNT] = {};

void initializeNetworkTimingEvents() {
  for (cudaEvent_t &event : networkTimingEvents) {
    cudaEventCreate(&event);
  }
}

void destroyNetworkTimingEvents() {
  for (cudaEvent_t &event : networkTimingEvents) {
    if (event != nullptr) {
      cudaEventDestroy(event);
      event = nullptr;
    }
  }
}

float elapsedNetworkTiming(NetworkTimingEvent start, NetworkTimingEvent end) {
  float milliseconds = 0.0f;
  cudaEventElapsedTime(&milliseconds, networkTimingEvents[start], networkTimingEvents[end]);
  return milliseconds;
}
#endif

void Boids::initializeNetworkPhones(const CameraCullData *cameras, uint32_t phoneCount) {
  ++networkInitializationCount;
  if (network_stream == nullptr) {
    cudaStreamCreate(&network_stream);
#if DEBUG_NETWORK_PIPELINE_TIMINGS
    initializeNetworkTimingEvents();
#endif
  }
  if (!phone_packet_send_threads.empty()) {
    Boids::stopPhoneNetworkSendLoops();
    for (std::thread &thread : phone_packet_send_threads) {
      thread.join();
    }
    phone_packet_send_threads.clear();
    phone_packet_ready_semaphore.clear();
  }
  if (phone_packet_sizes_ready_event != nullptr) {
    cudaEventDestroy(phone_packet_sizes_ready_event);
    phone_packet_sizes_ready_event = nullptr;
  }
  if (phone_packet_payloads_ready_event != nullptr) {
    cudaEventDestroy(phone_packet_payloads_ready_event);
    phone_packet_payloads_ready_event = nullptr;
  }
  if (host_phone_update_packets != nullptr) {
    for (uint32_t phoneIndex = 0; phoneIndex < networkPhoneCount; ++phoneIndex) {
      cudaFreeHost(host_phone_update_packets[phoneIndex]);
      cudaFreeHost(host_phone_new_packets[phoneIndex]);
    }
    cudaFreeHost(host_phone_update_packets);
    cudaFreeHost(host_phone_new_packets);
    cudaFreeHost(host_phone_update_payload_lengths);
    cudaFreeHost(host_phone_new_payload_lengths);
    host_phone_update_packets = nullptr;
    host_phone_new_packets = nullptr;
    host_phone_update_payload_lengths = nullptr;
    host_phone_new_payload_lengths = nullptr;
  }
  for (uint32_t *sortedIndices : hostPhoneSelectedBoidIndices) {
    cudaFree(sortedIndices);
  }
  for (int *slotMap : hostBoidSlotInPacketByPhone) {
    cudaFree(slotMap);
  }
  for (glm::vec3 *clientPositions : hostClientPositionsByPhone) {
    cudaFree(clientPositions);
  }
  for (Boids::UpdateBoidData *updatePacket : hostBoidUpdatePackets) {
    cudaFree(updatePacket);
  }
  for (Boids::NewBoidData *newPacket : hostBoidNewPackets) {
    cudaFree(newPacket);
  }
  for (uint32_t *packetEpochs : hostPacketEpochsByPhone) {
    cudaFree(packetEpochs);
  }
  for (uint32_t *boidIdsBySlot : hostBoidIdBySlotInPacket) {
    cudaFree(boidIdsBySlot);
  }
  for (uint8_t *freeFlags : hostFreeSlotFlagsByPhone) {
    cudaFree(freeFlags);
  }
  for (uint8_t *newFlags : hostNewBoidFlagsByPhone) {
    cudaFree(newFlags);
  }
  for (uint32_t *freeSlots : hostFreeSlotsByPhone) {
    cudaFree(freeSlots);
  }
  for (uint32_t *newRanks : hostNewRanksByPhone) {
    cudaFree(newRanks);
  }
  for (uint32_t *boidIdsBySlot : hostBoidIdBySlotInPacket) {
    cudaFree(boidIdsBySlot);
  }
  for (uint8_t *freeFlags : hostFreeSlotFlagsByPhone) {
    cudaFree(freeFlags);
  }
  for (uint8_t *newFlags : hostNewBoidFlagsByPhone) {
    cudaFree(newFlags);
  }
  for (uint32_t *freeSlots : hostFreeSlotsByPhone) {
    cudaFree(freeSlots);
  }
  for (uint32_t *newRanks : hostNewRanksByPhone) {
    cudaFree(newRanks);
  }
  hostPhoneSelectedBoidIndices.clear();
  hostBoidSlotInPacketByPhone.clear();
  hostClientPositionsByPhone.clear();
  hostBoidUpdatePackets.clear();
  hostBoidNewPackets.clear();
  hostPacketEpochsByPhone.clear();
  hostBoidIdBySlotInPacket.clear();
  hostFreeSlotFlagsByPhone.clear();
  hostNewBoidFlagsByPhone.clear();
  hostFreeSlotsByPhone.clear();
  hostNewRanksByPhone.clear();
  if (dev_networkCameras != nullptr) cudaFree(dev_networkCameras);
  cudaFree(dev_cellCameraMasks);
  dev_cellCameraMasks = nullptr;
  if (dev_phoneSelectedBoidIndices != nullptr) cudaFree(dev_phoneSelectedBoidIndices);
  if (dev_phoneVisibleCounts != nullptr) cudaFree(dev_phoneVisibleCounts);
  if (dev_boidSlotInPacketByPhone != nullptr) cudaFree(dev_boidSlotInPacketByPhone);
  if (dev_clientPositionsByPhone != nullptr) cudaFree(dev_clientPositionsByPhone);
  if (dev_boidUpdatePackets != nullptr) cudaFree(dev_boidUpdatePackets);
  if (dev_boidNewPackets != nullptr) cudaFree(dev_boidNewPackets);
  if (dev_packetEpochsByPhone != nullptr) cudaFree(dev_packetEpochsByPhone);
  if (dev_boidIdBySlotInPacket != nullptr) cudaFree(dev_boidIdBySlotInPacket);
  if (dev_freeSlotFlagsByPhone != nullptr) cudaFree(dev_freeSlotFlagsByPhone);
  if (dev_newBoidFlagsByPhone != nullptr) cudaFree(dev_newBoidFlagsByPhone);
  if (dev_freeSlotsByPhone != nullptr) cudaFree(dev_freeSlotsByPhone);
  if (dev_newRanksByPhone != nullptr) cudaFree(dev_newRanksByPhone);
  if (dev_phoneFreeCounts != nullptr) cudaFree(dev_phoneFreeCounts);
  if (dev_phoneNewCounts != nullptr) cudaFree(dev_phoneNewCounts);
  if (dev_phoneUpdatePayloadLengths != nullptr) cudaFree(dev_phoneUpdatePayloadLengths);
  if (dev_phoneNewPayloadLengths != nullptr) cudaFree(dev_phoneNewPayloadLengths);
  releaseCompactionBuffers();

  dev_networkCameras = nullptr;
  dev_phoneSelectedBoidIndices = nullptr;
  dev_phoneVisibleCounts = nullptr;
  dev_boidSlotInPacketByPhone = nullptr;
  dev_clientPositionsByPhone = nullptr;
  dev_boidUpdatePackets = nullptr;
  dev_boidNewPackets = nullptr;
  dev_packetEpochsByPhone = nullptr;
  dev_boidIdBySlotInPacket = nullptr;
  dev_freeSlotFlagsByPhone = nullptr;
  dev_newBoidFlagsByPhone = nullptr;
  dev_freeSlotsByPhone = nullptr;
  dev_newRanksByPhone = nullptr;
  dev_phoneFreeCounts = nullptr;
  dev_phoneNewCounts = nullptr;
  dev_phoneUpdatePayloadLengths = nullptr;
  dev_phoneNewPayloadLengths = nullptr;
  networkEpoch = 0;
  networkPhoneCount = phoneCount;
  if (phoneCount == 0) {
    return;
  }

  stop_phone_packet_send_loop = false;
  Boids::network_data_done_sending_latch = nullptr;
  phone_packet_ready_semaphore.reserve(phoneCount);
  phone_packet_send_threads.reserve(phoneCount);
  cudaMallocHost((void **)&host_phone_update_packets,
    phoneCount * sizeof(Boids::UpdateBoidData *));
  cudaMallocHost((void **)&host_phone_new_packets,
    phoneCount * sizeof(Boids::NewBoidData *));
  cudaMallocHost((void **)&host_phone_update_payload_lengths, phoneCount * sizeof(uint32_t));
  cudaMallocHost((void **)&host_phone_new_payload_lengths, phoneCount * sizeof(uint32_t));
  cudaEventCreateWithFlags(&phone_packet_sizes_ready_event, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&phone_packet_payloads_ready_event, cudaEventDisableTiming);
  for (uint32_t phoneIndex = 0; phoneIndex < phoneCount; ++phoneIndex) {
    cudaMallocHost((void **)&host_phone_update_packets[phoneIndex],
      MAX_BOIDS_PER_PHONE * sizeof(Boids::UpdateBoidData));
    cudaMallocHost((void **)&host_phone_new_packets[phoneIndex],
      MAX_BOIDS_PER_PHONE * sizeof(Boids::NewBoidData));
    host_phone_update_payload_lengths[phoneIndex] = 0;
    host_phone_new_payload_lengths[phoneIndex] = 0;
    phone_packet_ready_semaphore.emplace_back(std::make_unique<std::binary_semaphore>(0));
    phone_packet_send_threads.emplace_back(Boids::phoneNetworkSendLoop, phoneIndex);
  }

  hostPhoneSelectedBoidIndices.resize(phoneCount);
  for (uint32_t phoneIndex = 0; phoneIndex < phoneCount; ++phoneIndex) {
    cudaMalloc((void **)&hostPhoneSelectedBoidIndices[phoneIndex], MAX_BOIDS_PER_PHONE * sizeof(uint32_t));
    checkCUDAErrorWithLine("cudaMalloc phone selected-index buffer failed!");
  }

  cudaMalloc((void **)&dev_networkCameras, phoneCount * sizeof(Boids::CameraCullData));
  checkCUDAErrorWithLine("cudaMalloc network cameras failed!");
#if CULLING_TYPE == GPIC_GLINT_CULLING
  const size_t cellCount = NODE_STK_MAX_SIZE;
#else
  const size_t cellCount = getNetworkGridSnapshot().cellCount;
#endif
  const uint32_t cameraMaskWords = (phoneCount + 31) / 32;
  cudaMalloc((void **)&dev_cellCameraMasks,
    cellCount * cameraMaskWords * sizeof(uint32_t));
  checkCUDAErrorWithLine("cudaMalloc cell camera masks failed!");
  cudaMemcpyAsync(dev_networkCameras, cameras, phoneCount * sizeof(Boids::CameraCullData),
    cudaMemcpyHostToDevice, network_stream);
  checkCUDAErrorWithLine("cudaMemcpy initial network cameras failed!");
  cudaMalloc((void **)&dev_phoneSelectedBoidIndices, phoneCount * sizeof(uint32_t *));
  checkCUDAErrorWithLine("cudaMalloc phone selected-index pointer array failed!");
  cudaMemcpyAsync(dev_phoneSelectedBoidIndices, hostPhoneSelectedBoidIndices.data(),
    phoneCount * sizeof(uint32_t *), cudaMemcpyHostToDevice, network_stream);
  checkCUDAErrorWithLine("cudaMemcpy phone selected-index pointer array failed!");
  cudaMalloc((void **)&dev_phoneVisibleCounts, phoneCount * sizeof(int32_t));
  checkCUDAErrorWithLine("cudaMalloc phone visible count array failed!");

  hostBoidSlotInPacketByPhone.resize(phoneCount);
  hostClientPositionsByPhone.resize(phoneCount);
  hostBoidUpdatePackets.resize(phoneCount);
  hostBoidNewPackets.resize(phoneCount);
  hostPacketEpochsByPhone.resize(phoneCount);
  hostBoidIdBySlotInPacket.resize(phoneCount);
  hostFreeSlotFlagsByPhone.resize(phoneCount);
  hostNewBoidFlagsByPhone.resize(phoneCount);
  hostFreeSlotsByPhone.resize(phoneCount);
  hostNewRanksByPhone.resize(phoneCount);
  for (uint32_t phoneIndex = 0; phoneIndex < phoneCount; ++phoneIndex) {
    cudaMalloc((void **)&hostBoidSlotInPacketByPhone[phoneIndex], numObjects * sizeof(int));
    cudaMemsetAsync(hostBoidSlotInPacketByPhone[phoneIndex], 0xFF, numObjects * sizeof(int), network_stream);
    cudaMalloc((void **)&hostClientPositionsByPhone[phoneIndex], MAX_BOIDS_PER_PHONE * sizeof(glm::vec3));
    cudaMemsetAsync(hostClientPositionsByPhone[phoneIndex], 0, MAX_BOIDS_PER_PHONE * sizeof(glm::vec3), network_stream);
    cudaMalloc((void **)&hostBoidUpdatePackets[phoneIndex],
      MAX_BOIDS_PER_PHONE * sizeof(Boids::UpdateBoidData));
    cudaMalloc((void **)&hostBoidNewPackets[phoneIndex],
      MAX_BOIDS_PER_PHONE * sizeof(Boids::NewBoidData));
    cudaMalloc((void **)&hostPacketEpochsByPhone[phoneIndex], MAX_BOIDS_PER_PHONE * sizeof(uint32_t));
    cudaMemsetAsync(hostPacketEpochsByPhone[phoneIndex], 0xFF, MAX_BOIDS_PER_PHONE * sizeof(uint32_t), network_stream);
    cudaMalloc((void **)&hostBoidIdBySlotInPacket[phoneIndex], MAX_BOIDS_PER_PHONE * sizeof(uint32_t));
    cudaMemsetAsync(hostBoidIdBySlotInPacket[phoneIndex], 0xFF, MAX_BOIDS_PER_PHONE * sizeof(uint32_t), network_stream);
    cudaMalloc((void **)&hostFreeSlotFlagsByPhone[phoneIndex], MAX_BOIDS_PER_PHONE * sizeof(uint8_t));
    cudaMalloc((void **)&hostNewBoidFlagsByPhone[phoneIndex], MAX_BOIDS_PER_PHONE * sizeof(uint8_t));
    cudaMalloc((void **)&hostFreeSlotsByPhone[phoneIndex], MAX_BOIDS_PER_PHONE * sizeof(uint32_t));
    cudaMalloc((void **)&hostNewRanksByPhone[phoneIndex], MAX_BOIDS_PER_PHONE * sizeof(uint32_t));
    checkCUDAErrorWithLine("cudaMalloc network packet state failed!");
  }

  cudaMalloc((void **)&dev_boidSlotInPacketByPhone, phoneCount * sizeof(int *));
  cudaMalloc((void **)&dev_clientPositionsByPhone, phoneCount * sizeof(glm::vec3 *));
  cudaMalloc((void **)&dev_boidUpdatePackets, phoneCount * sizeof(Boids::UpdateBoidData *));
  cudaMalloc((void **)&dev_boidNewPackets, phoneCount * sizeof(Boids::NewBoidData *));
  cudaMalloc((void **)&dev_packetEpochsByPhone, phoneCount * sizeof(uint32_t *));
  cudaMalloc((void **)&dev_boidIdBySlotInPacket, phoneCount * sizeof(uint32_t *));
  cudaMalloc((void **)&dev_freeSlotFlagsByPhone, phoneCount * sizeof(uint8_t *));
  cudaMalloc((void **)&dev_newBoidFlagsByPhone, phoneCount * sizeof(uint8_t *));
  cudaMalloc((void **)&dev_freeSlotsByPhone, phoneCount * sizeof(uint32_t *));
  cudaMalloc((void **)&dev_newRanksByPhone, phoneCount * sizeof(uint32_t *));
  cudaMalloc((void **)&dev_phoneFreeCounts, phoneCount * sizeof(uint32_t));
  cudaMalloc((void **)&dev_phoneNewCounts, phoneCount * sizeof(uint32_t));
  cudaMalloc((void **)&dev_phoneUpdatePayloadLengths, phoneCount * sizeof(uint32_t));
  cudaMalloc((void **)&dev_phoneNewPayloadLengths, phoneCount * sizeof(uint32_t));
  cudaMemcpyAsync(dev_boidSlotInPacketByPhone, hostBoidSlotInPacketByPhone.data(), phoneCount * sizeof(int *), cudaMemcpyHostToDevice, network_stream);
  cudaMemcpyAsync(dev_clientPositionsByPhone, hostClientPositionsByPhone.data(), phoneCount * sizeof(glm::vec3 *), cudaMemcpyHostToDevice, network_stream);
  cudaMemcpyAsync(dev_boidUpdatePackets, hostBoidUpdatePackets.data(), phoneCount * sizeof(Boids::UpdateBoidData *), cudaMemcpyHostToDevice, network_stream);
  cudaMemcpyAsync(dev_boidNewPackets, hostBoidNewPackets.data(), phoneCount * sizeof(Boids::NewBoidData *), cudaMemcpyHostToDevice, network_stream);
  cudaMemcpyAsync(dev_packetEpochsByPhone, hostPacketEpochsByPhone.data(), phoneCount * sizeof(uint32_t *), cudaMemcpyHostToDevice, network_stream);
  cudaMemcpyAsync(dev_boidIdBySlotInPacket, hostBoidIdBySlotInPacket.data(), phoneCount * sizeof(uint32_t *), cudaMemcpyHostToDevice, network_stream);
  cudaMemcpyAsync(dev_freeSlotFlagsByPhone, hostFreeSlotFlagsByPhone.data(), phoneCount * sizeof(uint8_t *), cudaMemcpyHostToDevice, network_stream);
  cudaMemcpyAsync(dev_newBoidFlagsByPhone, hostNewBoidFlagsByPhone.data(), phoneCount * sizeof(uint8_t *), cudaMemcpyHostToDevice, network_stream);
  cudaMemcpyAsync(dev_freeSlotsByPhone, hostFreeSlotsByPhone.data(), phoneCount * sizeof(uint32_t *), cudaMemcpyHostToDevice, network_stream);
  cudaMemcpyAsync(dev_newRanksByPhone, hostNewRanksByPhone.data(), phoneCount * sizeof(uint32_t *), cudaMemcpyHostToDevice, network_stream);
  checkCUDAErrorWithLine("cudaMemcpy network packet state pointers failed!");

  // Combine existing device buffers through small device pointer tables.
  // Layout is [array type][phone]: free slots first, then new ranks.
  std::vector<uint8_t *> compactionMap(hostFreeSlotFlagsByPhone);
  compactionMap.insert(compactionMap.end(), hostNewBoidFlagsByPhone.begin(), hostNewBoidFlagsByPhone.end());
  std::vector<uint32_t *> compactionOutput(hostFreeSlotsByPhone);
  compactionOutput.insert(compactionOutput.end(), hostNewRanksByPhone.begin(), hostNewRanksByPhone.end());
  uint32_t *compactionSizeOut[] = {dev_phoneFreeCounts, dev_phoneNewCounts};
  const size_t listCount = 2 * static_cast<size_t>(phoneCount);
  const size_t numBlocksX = (MAX_BOIDS_PER_PHONE + 255) / 256;
  cudaMalloc((void **)&dev_compactionMap, listCount * sizeof(uint8_t *));
  cudaMalloc((void **)&dev_compactionOutput, listCount * sizeof(uint32_t *));
  cudaMalloc((void **)&dev_compactionSizeOut, 2 * sizeof(uint32_t *));
  cudaMalloc((void **)&dev_compactionScan, listCount * MAX_BOIDS_PER_PHONE * sizeof(uint32_t));
  cudaMalloc((void **)&dev_compactionBlockSums, listCount * numBlocksX * sizeof(uint32_t));
  cudaMalloc((void **)&dev_compactionBlockOffsets, listCount * numBlocksX * sizeof(uint32_t));
  checkCUDAErrorWithLine("cudaMalloc batched compaction buffers failed!");
  cudaMemcpyAsync(dev_compactionMap, compactionMap.data(), listCount * sizeof(uint8_t *), cudaMemcpyHostToDevice, network_stream);
  cudaMemcpyAsync(dev_compactionOutput, compactionOutput.data(), listCount * sizeof(uint32_t *), cudaMemcpyHostToDevice, network_stream);
  cudaMemcpyAsync(dev_compactionSizeOut, compactionSizeOut, 2 * sizeof(uint32_t *), cudaMemcpyHostToDevice, network_stream);
  cudaStreamSynchronize(network_stream);
  checkCUDAErrorWithLine("initialize batched compaction pointer tables failed!");

  const char *mode = "offline";
#if DISTRIBUOCEAN_ENABLE_NETWORK
  if (networkHostEnabled()) mode = "live";
#endif
  printf("[network-o1] event=initialized initialization=%u mode=%s virtualCameras=%u packetCameras=%u sendWorkers=%zu semaphores=%zu selectedArrays=%zu slotMaps=%zu updatePackets=%zu newPackets=%zu maskWordsPerCell=%u maskCells=%zu compactionLists=%zu compactionEntries=%zu slotCapacity=%u\n",
    networkInitializationCount, mode, NUM_VIRTUAL_CAMERAS, networkPhoneCount,
    phone_packet_send_threads.size(), phone_packet_ready_semaphore.size(),
    hostPhoneSelectedBoidIndices.size(), hostBoidSlotInPacketByPhone.size(),
    hostBoidUpdatePackets.size(), hostBoidNewPackets.size(), cameraMaskWords, cellCount,
    compactionMap.size(), listCount * MAX_BOIDS_PER_PHONE,
    static_cast<uint32_t>(MAX_BOIDS_PER_PHONE));
}

// Convert atomically appended survivor counts to the capped last-index convention used
// by packet construction.  Zero survivors becomes -1.
__global__ void kernCapVisibleCounts(uint32_t phoneCount, int32_t *visibleCounts) {
  const uint32_t phone = threadIdx.x + blockIdx.x * blockDim.x;
  if (phone < phoneCount) {
    visibleCounts[phone] = imin(visibleCounts[phone], MAX_BOIDS_PER_PHONE) - 1;
  }
}

__device__ bool tryQuantizeNetworkDelta(float delta, int16_t &result) {
  const float quantized = roundf(delta / networkPositionDeltaScale);
  if (!(quantized >= -32768.0f && quantized <= 32767.0f)) {
    return false;
  }
  result = static_cast<int16_t>(quantized);
  return true;
}

__device__ void markUpdateSlotFree(Boids::UpdateBoidData &update) {
  update.pos_delta[0] = static_cast<int16_t>(networkUpdateFreeComponent);
  update.pos_delta[1] = static_cast<int16_t>(networkUpdateFreeComponent);
  update.pos_delta[2] = static_cast<int16_t>(networkUpdateFreeComponent);
}

__device__ bool usePolarNewBoidEncoding(const glm::vec3 &position,
  const Boids::CameraCullData &camera) {
#if CULL_TYPE == DIST_VIEW
  return false;
#elif CULL_TYPE == DIST_SPHERE
  return true;
#elif CULL_TYPE == MIXED
  return !isInsideCameraFrustum(position, camera, 0.0f);
#endif
}

__device__ uint8_t quantizeUnitFloat(float value) {
  return static_cast<uint8_t>(roundf(fminf(1.0f, fmaxf(0.0f, value)) * 0xFF));
}

__device__ uint16_t quantizeNetworkDepth(float distance) {
  return static_cast<uint16_t>(roundf(fminf(1.0f,
    fmaxf(0.0f, distance / networkPositionDepthMaxDistance)) * 0xFFFF));
}

__device__ float dequantizeNetworkDepth(uint16_t depth) {
  return static_cast<float>(depth) * networkPositionDepthMaxDistance / 0xFFFF;
}

__device__ glm::vec3 encodeNewBoidPosition(Boids::NewBoidData &boidNewData,
  uint16_t slot, const glm::vec3 &position, const Boids::CameraCullData &camera) {
  const glm::vec3 offset = position - camera.position;
  const float distance = glm::length(offset);
  const uint16_t depth = quantizeNetworkDepth(distance);
  bool usePolar = usePolarNewBoidEncoding(position, camera);

  if (!usePolar) {
    const glm::vec4 clipPosition = camera.projMat * glm::vec4(position, 1.0f);
    if (clipPosition.w > 0.0f) {
      const float ndcX = clipPosition.x / clipPosition.w;
      const float ndcY = clipPosition.y / clipPosition.w;
      const uint8_t encodedX = quantizeUnitFloat(ndcX * 0.5f + 0.5f);
      const uint8_t encodedY = quantizeUnitFloat(ndcY * 0.5f + 0.5f);
      boidNewData.new_idx_slot = slot;
      boidNewData.position.view = { encodedX, encodedY, depth };

      const glm::mat4 inverseProjView = glm::inverse(camera.projMat);
      const float decodedNdcX = static_cast<float>(encodedX) * 2.0f / 255.0f - 1.0f;
      const float decodedNdcY = static_cast<float>(encodedY) * 2.0f / 255.0f - 1.0f;
      glm::vec4 farPoint = inverseProjView * glm::vec4(decodedNdcX, decodedNdcY, 1.0f, 1.0f);
      farPoint /= farPoint.w;
      const glm::vec3 ray = glm::normalize(glm::vec3(farPoint) - camera.position);
      return camera.position + ray * dequantizeNetworkDepth(depth);
    }
    usePolar = true;
  }

  constexpr float pi = 3.14159265358979323846f;
  constexpr float twoPi = 6.28318530717958647692f;
  const glm::vec3 direction = distance > 0.00001f ? offset / distance : glm::vec3(0.0f, 0.0f, 1.0f);
  float azimuth = atan2f(direction.y, direction.x);
  if (azimuth < 0.0f) azimuth += twoPi;
  const float elevation = asinf(fminf(1.0f, fmaxf(-1.0f, direction.z)));
  const uint8_t encodedAzimuth = quantizeUnitFloat(azimuth / twoPi);
  const uint8_t encodedElevation = quantizeUnitFloat(elevation / pi + 0.5f);
  boidNewData.new_idx_slot = slot | Boids::NEW_BOID_POLAR_ENCODING_BIT;
  boidNewData.position.polar = { encodedAzimuth, encodedElevation, depth };

  const float decodedAzimuth = static_cast<float>(encodedAzimuth) * twoPi / 255.0f;
  const float decodedElevation = static_cast<float>(encodedElevation) * pi / 255.0f - pi * 0.5f;
  const float cosElevation = cosf(decodedElevation);
  const glm::vec3 decodedDirection(cosElevation * cosf(decodedAzimuth),
    cosElevation * sinf(decodedAzimuth), sinf(decodedElevation));
  return camera.position + decodedDirection * dequantizeNetworkDepth(depth);
}

__global__ void kernBuildNetworkPackets(uint32_t phoneCount, uint32_t currentEpoch,
  const glm::vec3 *boidPositions, 
#if SIMULATION_TYPE != GLINT_SIMULATION
  const uint32_t *boidIds,
#endif
  uint32_t **selectedBoidIndicesByPhone, const int32_t *visibleLastIndices,
  int **boidSlotInPacketByPhone, glm::vec3 **clientPositionsByPhone,
  Boids::UpdateBoidData **boidUpdatePackets, Boids::NewBoidData **boidNewPackets,
  uint32_t **packetEpochsByPhone, uint8_t **newBoidFlagsByPhone) {
  const uint32_t linearIndex = threadIdx.x + blockIdx.x * blockDim.x;
  const uint32_t phoneIndex = linearIndex / MAX_BOIDS_PER_PHONE;
  const uint32_t selectedRank = linearIndex % MAX_BOIDS_PER_PHONE;
  if (phoneIndex >= phoneCount) {
    return;
  }
  const int32_t visibleLastIndex = visibleLastIndices[phoneIndex];
  if (visibleLastIndex < 0 || selectedRank > static_cast<uint32_t>(visibleLastIndex)) {
    newBoidFlagsByPhone[phoneIndex][selectedRank] = 0;
    return;
  }

  const uint32_t currentBoidIndex = selectedBoidIndicesByPhone[phoneIndex][selectedRank];
  const glm::vec3 &position = boidPositions[currentBoidIndex];
  if (!isfinite(position.x) || !isfinite(position.y) || !isfinite(position.z)) {
    newBoidFlagsByPhone[phoneIndex][selectedRank] = 0;
    return;
  }
#if SIMULATION_TYPE == GLINT_SIMULATION
  const uint32_t stableBoidId = currentBoidIndex;
#else
  const uint32_t stableBoidId = boidIds[currentBoidIndex];
#endif
  const int slotInPacket = boidSlotInPacketByPhone[phoneIndex][stableBoidId];
  if (slotInPacket > -1) {
    newBoidFlagsByPhone[phoneIndex][selectedRank] = 0;
    // Existing boid: encode current position relative to the client's estimate.
    glm::vec3 &clientPosition = clientPositionsByPhone[phoneIndex][slotInPacket];
    const glm::vec3 delta = position - clientPosition;
    int16_t deltaX, deltaY, deltaZ;
    if (!tryQuantizeNetworkDelta(delta.x, deltaX) ||
        !tryQuantizeNetworkDelta(delta.y, deltaY) ||
        !tryQuantizeNetworkDelta(delta.z, deltaZ)) {
      newBoidFlagsByPhone[phoneIndex][selectedRank] = 1;
      return;
    }
    if (deltaX == -1 && deltaY == -1 && deltaZ == -1) {
      deltaZ = -2;
    }

    Boids::UpdateBoidData &boidUpdatePacketData = boidUpdatePackets[phoneIndex][slotInPacket];
    boidUpdatePacketData.pos_delta[0] = deltaX;
    boidUpdatePacketData.pos_delta[1] = deltaY;
    boidUpdatePacketData.pos_delta[2] = deltaZ;

    clientPosition += glm::vec3(deltaX, deltaY, deltaZ) * networkPositionDeltaScale;
    packetEpochsByPhone[phoneIndex][slotInPacket] = currentEpoch;
  } else {
    // Mark if new boid to create later
    newBoidFlagsByPhone[phoneIndex][selectedRank] = 1;
  }
}

__global__ void kernClearFreePacketSlots(uint32_t phoneCount, uint32_t currentEpoch,
  int **boidSlotInPacketByPhone, uint32_t **boidIdBySlotInPacket,
  uint32_t **packetEpochsByPhone, Boids::UpdateBoidData **boidUpdatePackets,
  uint8_t **freeSlotFlagsByPhone) {
  const uint32_t linearIndex = threadIdx.x + blockIdx.x * blockDim.x;
  const uint32_t phoneIndex = linearIndex / MAX_BOIDS_PER_PHONE;
  const uint32_t slot = linearIndex % MAX_BOIDS_PER_PHONE;
  if (phoneIndex >= phoneCount) {
    return;
  }

  uint32_t &epoch = packetEpochsByPhone[phoneIndex][slot];
  const bool isFree = epoch == UINT32_MAX || epoch < currentEpoch;
  if (isFree) {
    if (epoch < currentEpoch) {
      const uint32_t stableBoidId = boidIdBySlotInPacket[phoneIndex][slot];
      if (stableBoidId != UINT32_MAX) {
        boidSlotInPacketByPhone[phoneIndex][stableBoidId] = -1;
      }
      boidIdBySlotInPacket[phoneIndex][slot] = UINT32_MAX;
      epoch = UINT32_MAX;
    }
    markUpdateSlotFree(boidUpdatePackets[phoneIndex][slot]);
  }
  freeSlotFlagsByPhone[phoneIndex][slot] = isFree;
}

__global__ void kernAssignNewPacketSlots(uint32_t phoneCount, uint32_t currentEpoch,
  const glm::vec3 *boidPositions, 
#if SIMULATION_TYPE != GLINT_SIMULATION
  const uint32_t *boidIds,
#endif
  const Boids::CameraCullData *cameras, uint32_t **selectedBoidIndicesByPhone,
  uint32_t **newRanksByPhone, const uint32_t *newCounts,
  uint32_t **freeSlotsByPhone, const uint32_t *freeCounts,
  int **boidSlotInPacketByPhone, uint32_t **boidIdBySlotInPacket,
  uint32_t **packetEpochsByPhone, glm::vec3 **clientPositionsByPhone,
  Boids::NewBoidData **boidNewPackets) {
  const uint32_t linearIndex = threadIdx.x + blockIdx.x * blockDim.x;
  const uint32_t phoneIndex = linearIndex / MAX_BOIDS_PER_PHONE;
  const uint32_t newIndex = linearIndex % MAX_BOIDS_PER_PHONE;
  if (phoneIndex >= phoneCount || newIndex >= newCounts[phoneIndex] ||
      newIndex >= freeCounts[phoneIndex]) {
    return;
  }

  const uint32_t selectedRank = newRanksByPhone[phoneIndex][newIndex];
  const uint32_t slot = freeSlotsByPhone[phoneIndex][newIndex];
  const uint32_t currentBoidIndex = selectedBoidIndicesByPhone[phoneIndex][selectedRank];

#if SIMULATION_TYPE == GLINT_SIMULATION
  const uint32_t stableBoidId = currentBoidIndex;
#else
  const uint32_t stableBoidId = boidIds[currentBoidIndex];
#endif

  boidSlotInPacketByPhone[phoneIndex][stableBoidId] = static_cast<int>(slot);
  boidIdBySlotInPacket[phoneIndex][slot] = stableBoidId;
  packetEpochsByPhone[phoneIndex][slot] = currentEpoch;

  Boids::NewBoidData &boidNewData = boidNewPackets[phoneIndex][newIndex];
  clientPositionsByPhone[phoneIndex][slot] = encodeNewBoidPosition(boidNewData,
    static_cast<uint16_t>(slot), boidPositions[currentBoidIndex], cameras[phoneIndex]);
}

__global__ void kernDeriveNetworkPayloadLengths(uint32_t phoneCount,
  uint32_t currentEpoch, uint32_t **packetEpochsByPhone,
  const uint32_t *newCounts, uint32_t *updatePayloadLengths,
  uint32_t *newPayloadLengths) {
  const uint32_t phoneIndex = blockIdx.x;
  if (phoneIndex >= phoneCount) {
    return;
  }

  uint32_t localHighWater = 0;
  for (uint32_t slot = threadIdx.x; slot < MAX_BOIDS_PER_PHONE; slot += blockDim.x) {
    if (packetEpochsByPhone[phoneIndex][slot] == currentEpoch) {
      localHighWater = slot + 1;
    }
  }

  __shared__ uint32_t blockHighWater[blockSize];
  blockHighWater[threadIdx.x] = localHighWater;
  __syncthreads();
  for (uint32_t offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      blockHighWater[threadIdx.x] = imax(blockHighWater[threadIdx.x],
        blockHighWater[threadIdx.x + offset]);
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    updatePayloadLengths[phoneIndex] = blockHighWater[0] * sizeof(Boids::UpdateBoidData);
    newPayloadLengths[phoneIndex] = newCounts[phoneIndex] * sizeof(Boids::NewBoidData);
  }
}

void Boids::createNetworkPackets() {
  if (networkPhoneCount == 0) {
    return;
  }

  cudaStreamWaitEvent(network_stream, simulationSnapshotReadyEvent, 0);
#if DEBUG_NETWORK_PIPELINE_TIMINGS
  cudaEventRecord(networkTimingEvents[NETWORK_TIMING_START], network_stream);
#endif
#if CULLING_TYPE == GPIC_CULLING
  const auto grid = getNetworkGridSnapshot();
  cudaMemsetAsync(dev_cellCameraMasks, 0,
    static_cast<size_t>(grid.cellCount) * ((networkPhoneCount + 31) / 32) * sizeof(uint32_t),
    network_stream);
  const dim3 registrationThreads(32, 4);
  const dim3 registrationBlocks((grid.cellCount + 31) / 32, (networkPhoneCount + 3) / 4);
  gpicCullQueryRegisteringGrid<<<registrationBlocks, registrationThreads, 0, network_stream>>>(
    grid, networkPhoneCount, dev_networkCameras, dev_cellCameraMasks);
  checkCUDAErrorWithLine("G-PICS grid registration failed!");
#elif CULLING_TYPE == GPIC_GLINT_CULLING
    const auto glint_snap = getNetworkGlintSnapshot();
    cudaMemsetAsync(dev_cellCameraMasks, 0, static_cast<size_t>(glint_snap.leafCount) * ((networkPhoneCount + 31) / 32) * sizeof(uint32_t),
    network_stream);
    const dim3 registrationThreads(32, 4);
    const dim3 registrationBlocks((glint_snap.leafCount + 31) / 32, (networkPhoneCount + 3) / 4);
    gpicCullQueryRegisteringGridGlint<<<registrationBlocks, registrationThreads, 0, network_stream>>>(
      glint_snap, networkPhoneCount, dev_networkCameras, dev_cellCameraMasks);
    checkCUDAErrorWithLine("G-PICS GLINT leaf registration failed!");
#endif
#if DEBUG_NETWORK_PIPELINE_TIMINGS
  cudaEventRecord(networkTimingEvents[NETWORK_TIMING_REGISTER], network_stream);
#endif

  cudaMemsetAsync(dev_phoneVisibleCounts, 0, networkPhoneCount * sizeof(int32_t), network_stream);
#if CULLING_TYPE == GPIC_CULLING
  const dim3 nodeBlocks(grid.cellCount);
  const size_t nodeSharedBytes = GPIC_SMEM_TILE_SIZE * sizeof(glm::vec3) +
    static_cast<size_t>(networkPhoneCount) * sizeof(uint32_t);
  gpicNodeProcessing<<<nodeBlocks, blockSize, nodeSharedBytes, network_stream>>>(grid, networkPhoneCount,
    dev_cellCameraMasks, dev_pos_snapshot, dev_networkCameras,
    dev_phoneVisibleCounts, dev_phoneSelectedBoidIndices);
  checkCUDAErrorWithLine("G-PICS node processing failed!");
#elif CULLING_TYPE == GPIC_GLINT_CULLING
 const size_t nodeSharedBytes = GPIC_SMEM_TILE_SIZE * sizeof(glm::vec3) +
    static_cast<size_t>(networkPhoneCount) * sizeof(uint32_t);
  gpicNodeProcessingGlint<<<glint_snap.leafCount, blockSize, nodeSharedBytes, network_stream>>>(
    glint_snap, networkPhoneCount, dev_cellCameraMasks, dev_pos_snapshot, dev_networkCameras,
    dev_phoneVisibleCounts, dev_phoneSelectedBoidIndices);
  checkCUDAErrorWithLine("G-PICS GLINT leaf processing failed!");
#else
  dim3 blocksPerGrid((numObjects + blockSize - 1) / blockSize);
  kernCullBoidsByCameras<<<blocksPerGrid, blockSize, 0, network_stream>>>(numObjects, dev_pos_snapshot,
    dev_networkCameras, networkPhoneCount, dev_phoneVisibleCounts, dev_phoneSelectedBoidIndices);
  checkCUDAErrorWithLine("kernCullBoidsByCameras failed!");
#endif
#if DEBUG_NETWORK_PIPELINE_TIMINGS
  cudaEventRecord(networkTimingEvents[NETWORK_TIMING_CULL], network_stream);
#endif

  kernCapVisibleCounts<<<(networkPhoneCount + blockSize - 1) / blockSize, blockSize, 0, network_stream>>>(
    networkPhoneCount, dev_phoneVisibleCounts);
  checkCUDAErrorWithLine("kernCapVisibleCounts failed!");
#if DEBUG_NETWORK_PIPELINE_TIMINGS
  cudaEventRecord(networkTimingEvents[NETWORK_TIMING_VISIBLE_COUNT], network_stream);
#endif

  const uint32_t packetWorkItems = networkPhoneCount * MAX_BOIDS_PER_PHONE;
  dim3 packetBlocksPerGrid((packetWorkItems + blockSize - 1) / blockSize);
  const uint32_t currentEpoch = networkEpoch++;
#if SIMULATION_TYPE == GLINT_SIMULATION
  kernBuildNetworkPackets<<<packetBlocksPerGrid, blockSize, 0, network_stream>>>(networkPhoneCount,
    currentEpoch, dev_pos_snapshot, dev_phoneSelectedBoidIndices, dev_phoneVisibleCounts,
    dev_boidSlotInPacketByPhone, dev_clientPositionsByPhone, dev_boidUpdatePackets,
    dev_boidNewPackets, dev_packetEpochsByPhone, dev_newBoidFlagsByPhone);
#else
  kernBuildNetworkPackets<<<packetBlocksPerGrid, blockSize, 0, network_stream>>>(networkPhoneCount,
    currentEpoch, dev_pos_snapshot, dev_boidIds_snapshot, dev_phoneSelectedBoidIndices, dev_phoneVisibleCounts,
    dev_boidSlotInPacketByPhone, dev_clientPositionsByPhone, dev_boidUpdatePackets,
    dev_boidNewPackets, dev_packetEpochsByPhone, dev_newBoidFlagsByPhone);
#endif
  checkCUDAErrorWithLine("kernBuildNetworkPackets failed!");
#if DEBUG_NETWORK_PIPELINE_TIMINGS
  cudaEventRecord(networkTimingEvents[NETWORK_TIMING_BUILD_EXISTING], network_stream);
#endif

  kernClearFreePacketSlots<<<packetBlocksPerGrid, blockSize, 0, network_stream>>>(networkPhoneCount,
    currentEpoch, dev_boidSlotInPacketByPhone, dev_boidIdBySlotInPacket,
    dev_packetEpochsByPhone, dev_boidUpdatePackets, dev_freeSlotFlagsByPhone);
  checkCUDAErrorWithLine("kernClearFreePacketSlots failed!");
#if DEBUG_NETWORK_PIPELINE_TIMINGS
  cudaEventRecord(networkTimingEvents[NETWORK_TIMING_CLEAR_SLOTS], network_stream);
#endif

  batch_stream_compaction(MAX_BOIDS_PER_PHONE, networkPhoneCount, 2,
    dev_compactionOutput, nullptr, dev_compactionMap, dev_compactionScan,
    dev_compactionBlockSums, dev_compactionBlockOffsets, dev_compactionSizeOut,
    network_stream);
  checkCUDAErrorWithLine("batched packet compaction failed!");
#if DEBUG_NETWORK_PIPELINE_TIMINGS
  cudaEventRecord(networkTimingEvents[NETWORK_TIMING_COMPACT], network_stream);
#endif

#if DEBUG_PACKET_LENGTHS
  std::vector<uint32_t> newBoidCounts(networkPhoneCount);
  std::vector<int32_t> visibleLastIndices(networkPhoneCount);
  cudaMemcpyAsync(newBoidCounts.data(), dev_phoneNewCounts,
    networkPhoneCount * sizeof(uint32_t), cudaMemcpyDeviceToHost, network_stream);
  checkCUDAErrorWithLine("cudaMemcpy compacted new-boid counts failed!");
  cudaMemcpyAsync(visibleLastIndices.data(), dev_phoneVisibleCounts,
    networkPhoneCount * sizeof(int32_t), cudaMemcpyDeviceToHost, network_stream);
  checkCUDAErrorWithLine("cudaMemcpy visible boid counts failed!");
  cudaStreamSynchronize(network_stream);
  uint64_t totalUpdates = 0;
  uint64_t totalNewBoids = 0;
  uint32_t emptyPhones = 0;
  uint32_t fullPhones = 0;
  for (uint32_t phone_idx = 0; phone_idx < networkPhoneCount; ++phone_idx) {
    const uint32_t selectedCount = visibleLastIndices[phone_idx] < 0 ? 0u :
      static_cast<uint32_t>(visibleLastIndices[phone_idx]) + 1u;
    const uint32_t updateCount = selectedCount - newBoidCounts[phone_idx];
    totalUpdates += updateCount;
    totalNewBoids += newBoidCounts[phone_idx];
    emptyPhones += selectedCount == 0;
    fullPhones += updateCount >= MAX_BOIDS_PER_PHONE-1;
  }
  printf("All phones: %llu boid updates (%llu record bytes), %llu new boids (%llu record bytes), %u/%u phones with no selected boids, %u/%u phones with full boids\n",
    static_cast<unsigned long long>(totalUpdates),
    static_cast<unsigned long long>(totalUpdates * sizeof(Boids::UpdateBoidData)),
    static_cast<unsigned long long>(totalNewBoids),
    static_cast<unsigned long long>(totalNewBoids * sizeof(Boids::NewBoidData)),
    emptyPhones, networkPhoneCount, fullPhones, networkPhoneCount);
#endif

  kernAssignNewPacketSlots<<<packetBlocksPerGrid, blockSize, 0, network_stream>>>(networkPhoneCount,
    currentEpoch, dev_pos_snapshot,
#if SIMULATION_TYPE != GLINT_SIMULATION
    dev_boidIds_snapshot,
#endif
    dev_networkCameras, dev_phoneSelectedBoidIndices,
    dev_newRanksByPhone, dev_phoneNewCounts, dev_freeSlotsByPhone, dev_phoneFreeCounts,
    dev_boidSlotInPacketByPhone, dev_boidIdBySlotInPacket, dev_packetEpochsByPhone,
    dev_clientPositionsByPhone, dev_boidNewPackets);
  checkCUDAErrorWithLine("kernAssignNewPacketSlots failed!");
#if DEBUG_NETWORK_PIPELINE_TIMINGS
  cudaEventRecord(networkTimingEvents[NETWORK_TIMING_ASSIGN_NEW], network_stream);
#endif

  kernDeriveNetworkPayloadLengths<<<networkPhoneCount, blockSize, 0, network_stream>>>(networkPhoneCount,
    currentEpoch, dev_packetEpochsByPhone, dev_phoneNewCounts,
    dev_phoneUpdatePayloadLengths, dev_phoneNewPayloadLengths);
  checkCUDAErrorWithLine("kernDeriveNetworkPayloadLengths failed!");
#if DEBUG_NETWORK_PIPELINE_TIMINGS
  cudaEventRecord(networkTimingEvents[NETWORK_TIMING_LENGTHS], network_stream);
#endif

  cudaStreamSynchronize(network_stream);
  if (currentEpoch == 0) {
    printf("[network-o1] event=first-build initialization=%u sequence=%u packetCameras=%u packetWorkItems=%u packetBlocks=%u blockSize=%u lengthBlocks=%u compactionLists=%zu\n",
      networkInitializationCount, currentEpoch, networkPhoneCount, packetWorkItems,
      packetBlocksPerGrid.x, static_cast<uint32_t>(blockSize), networkPhoneCount,
      2 * static_cast<size_t>(networkPhoneCount));
  }
#if DEBUG_NETWORK_PIPELINE_TIMINGS
  printf("network GPU ms | register %.3f | cull+append %.3f | cap %.3f | existing %.3f | clear %.3f | compact %.3f | new %.3f | lengths %.3f | total %.3f\n",
    elapsedNetworkTiming(NETWORK_TIMING_START, NETWORK_TIMING_REGISTER),
    elapsedNetworkTiming(NETWORK_TIMING_REGISTER, NETWORK_TIMING_CULL),
    elapsedNetworkTiming(NETWORK_TIMING_CULL, NETWORK_TIMING_VISIBLE_COUNT),
    elapsedNetworkTiming(NETWORK_TIMING_VISIBLE_COUNT, NETWORK_TIMING_BUILD_EXISTING),
    elapsedNetworkTiming(NETWORK_TIMING_BUILD_EXISTING, NETWORK_TIMING_CLEAR_SLOTS),
    elapsedNetworkTiming(NETWORK_TIMING_CLEAR_SLOTS, NETWORK_TIMING_COMPACT),
    elapsedNetworkTiming(NETWORK_TIMING_COMPACT, NETWORK_TIMING_ASSIGN_NEW),
    elapsedNetworkTiming(NETWORK_TIMING_ASSIGN_NEW, NETWORK_TIMING_LENGTHS),
    elapsedNetworkTiming(NETWORK_TIMING_START, NETWORK_TIMING_LENGTHS));
#endif
}

void Boids::cullBoidsByCameras(const CameraCullData *cameras, bool *cameraChanged,
  uint32_t phoneCount) {
  if (phoneCount != networkPhoneCount) {
    initializeNetworkPhones(cameras, phoneCount);
  }
  if (phoneCount == 0) {
    return;
  }

  for (uint32_t phone_idx = 0; phone_idx < phoneCount; phone_idx++) {
    if (!cameraChanged[phone_idx]) {
      continue;
    }
    cudaMemcpyAsync(dev_networkCameras + phone_idx, cameras + phone_idx,
      sizeof(CameraCullData), cudaMemcpyHostToDevice, network_stream);
    checkCUDAErrorWithLine("cudaMemcpy changed network camera failed!");
    cameraChanged[phone_idx] = false;
  }

  createNetworkPackets();
}

uint32_t* const* Boids::getDevicePhoneSelectedBoidIndices() {
  return dev_phoneSelectedBoidIndices;
}

const int32_t* Boids::getDevicePhoneVisibleCounts() {
  return dev_phoneVisibleCounts;
}

const uint32_t* Boids::getDevicePhoneUpdatePayloadLengths() {
  return dev_phoneUpdatePayloadLengths;
}

const uint32_t* Boids::getDevicePhoneNewPayloadLengths() {
  return dev_phoneNewPayloadLengths;
}

Boids::UpdateBoidData* const* Boids::getDevicePhoneUpdatePayloads() {
  return dev_boidUpdatePackets;
}

Boids::NewBoidData* const* Boids::getDevicePhoneNewPayloads() {
  return dev_boidNewPackets;
}


void releaseNetworkBuffers() {
  Boids::stopPhoneNetworkSendLoops();
  for (std::thread &thread : phone_packet_send_threads) {
    if (thread.joinable()) {
      thread.join();
    }
  }
  phone_packet_send_threads.clear();
  phone_packet_ready_semaphore.clear();
  for (uint32_t phoneIndex = 0; phoneIndex < networkPhoneCount; ++phoneIndex) {
    if (host_phone_update_packets != nullptr) cudaFreeHost(host_phone_update_packets[phoneIndex]);
    if (host_phone_new_packets != nullptr) cudaFreeHost(host_phone_new_packets[phoneIndex]);
  }
  if (host_phone_update_packets != nullptr) cudaFreeHost(host_phone_update_packets);
  if (host_phone_new_packets != nullptr) cudaFreeHost(host_phone_new_packets);
  if (host_phone_update_payload_lengths != nullptr) cudaFreeHost(host_phone_update_payload_lengths);
  if (host_phone_new_payload_lengths != nullptr) cudaFreeHost(host_phone_new_payload_lengths);
  host_phone_update_packets = nullptr;
  host_phone_new_packets = nullptr;
  host_phone_update_payload_lengths = nullptr;
  host_phone_new_payload_lengths = nullptr;
  if (phone_packet_sizes_ready_event != nullptr) {
    cudaEventDestroy(phone_packet_sizes_ready_event);
    phone_packet_sizes_ready_event = nullptr;
  }
  if (phone_packet_payloads_ready_event != nullptr) {
    cudaEventDestroy(phone_packet_payloads_ready_event);
    phone_packet_payloads_ready_event = nullptr;
  }

  for (int *slotMap : hostBoidSlotInPacketByPhone) {
    cudaFree(slotMap);
  }
  for (glm::vec3 *clientPositions : hostClientPositionsByPhone) {
    cudaFree(clientPositions);
  }
  for (Boids::UpdateBoidData *updatePacket : hostBoidUpdatePackets) {
    cudaFree(updatePacket);
  }
  for (Boids::NewBoidData *newPacket : hostBoidNewPackets) {
    cudaFree(newPacket);
  }
  for (uint32_t *packetEpochs : hostPacketEpochsByPhone) {
    cudaFree(packetEpochs);
  }
  cudaFree(dev_networkCameras);
  cudaFree(dev_cellCameraMasks);
  dev_cellCameraMasks = nullptr;
  cudaFree(dev_phoneSelectedBoidIndices);
  cudaFree(dev_phoneVisibleCounts);
  cudaFree(dev_boidSlotInPacketByPhone);
  cudaFree(dev_clientPositionsByPhone);
  cudaFree(dev_boidUpdatePackets);
  cudaFree(dev_boidNewPackets);
  cudaFree(dev_packetEpochsByPhone);
  cudaFree(dev_boidIdBySlotInPacket);
  cudaFree(dev_freeSlotFlagsByPhone);
  cudaFree(dev_newBoidFlagsByPhone);
  cudaFree(dev_freeSlotsByPhone);
  cudaFree(dev_newRanksByPhone);
  cudaFree(dev_phoneFreeCounts);
  cudaFree(dev_phoneNewCounts);
  cudaFree(dev_phoneUpdatePayloadLengths);
  cudaFree(dev_phoneNewPayloadLengths);
  releaseCompactionBuffers();
  if (network_stream != nullptr) {
#if DEBUG_NETWORK_PIPELINE_TIMINGS
    destroyNetworkTimingEvents();
#endif
    cudaStreamDestroy(network_stream);
    network_stream = nullptr;
  }

}

void Boids::requestNetworkPacket(const CameraCullData *cameras, bool *cameraChanged,
  uint32_t phoneCount) {
  bool expected = false;
  if (!network_packet_request_outstanding.compare_exchange_strong(expected, true,
      std::memory_order_acq_rel)) {
    return;
  }

  prepareSimulationSnapshotsForNetwork();
  queuedNetworkCameras.assign(cameras, cameras + phoneCount);
  queuedNetworkCameraChanged = std::make_unique<bool[]>(phoneCount);
  for (uint32_t phoneIndex = 0; phoneIndex < phoneCount; ++phoneIndex) {
    queuedNetworkCameraChanged[phoneIndex] = cameraChanged[phoneIndex];
    cameraChanged[phoneIndex] = false;
  }
  queuedNetworkPhoneCount = phoneCount;
  ready_create_network_packet_semaphore.release();
#if DEBUG_PAUSE_SIMULATION_FOR_NETWORK
  // The main simulation thread cannot enqueue the next step until the worker
  // finishes the packet build and GPU-to-host copies.
  network_packet_build_done.acquire();
#endif
}

void Boids::stopNetworkPacketCreationLoop() {
  std::lock_guard<std::mutex> lock(ready_request_network_packet_lock);
  stop_network_packet_creation_loop = true;
  if (ready_request_network_packet) {
    ready_request_network_packet = false;
    ready_create_network_packet_semaphore.release();
  }
}

void Boids::stopPhoneNetworkSendLoops() {
  if (network_data_done_sending_latch != nullptr) {
    network_data_done_sending_latch->wait();
  }
  if (stop_phone_packet_send_loop.exchange(true)) {
    return;
  }
  for (const auto &semaphore : phone_packet_ready_semaphore) {
    semaphore->release();
  }
}

#if DISTRIBUOCEAN_ENABLE_NETWORK
namespace {
  template<typename T>
  std::vector<T> copyReferenceBuffer(const T *source, size_t count) {
    std::vector<T> result(count);
    if (count != 0) {
      const auto error = cudaMemcpy(result.data(), source, count * sizeof(T), cudaMemcpyDeviceToHost);
      if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    }
    return result;
  }

  void captureNetworkReference(const Boids::NetworkReferenceRequest &request,
    const Boids::CameraCullData &wireCamera) {
    const auto phone = request.cameraIndex;
    const auto last = copyReferenceBuffer(dev_phoneVisibleCounts + phone, 1)[0];
    if (last < -1 || last >= MAX_BOIDS_PER_PHONE) throw std::range_error("Invalid selected count");
    const auto selected = copyReferenceBuffer(hostPhoneSelectedBoidIndices[phone], static_cast<size_t>(last + 1));
    const auto positions = copyReferenceBuffer(dev_pos_snapshot, numObjects);
#if SIMULATION_TYPE == GLINT_SIMULATION
    const std::vector<uint32_t> stableIds;
#else
    const auto stableIds = copyReferenceBuffer(dev_boidIds_snapshot, numObjects);
#endif
    const auto epochs = copyReferenceBuffer(hostPacketEpochsByPhone[phone], MAX_BOIDS_PER_PHONE);
    const auto slotIds = copyReferenceBuffer(hostBoidIdBySlotInPacket[phone], MAX_BOIDS_PER_PHONE);
    const auto estimates = copyReferenceBuffer(hostClientPositionsByPhone[phone], MAX_BOIDS_PER_PHONE);
    const auto rows = Boids::buildNetworkReferenceRows(request.sequence, positions, stableIds,
      selected, epochs, slotIds, estimates);
    const auto actualCamera = copyReferenceBuffer(dev_networkCameras + phone, 1)[0];
    const auto updateLength = copyReferenceBuffer(dev_phoneUpdatePayloadLengths + phone, 1)[0];
    const auto newLength = copyReferenceBuffer(dev_phoneNewPayloadLengths + phone, 1)[0];
    if (updateLength > MAX_BOIDS_PER_PHONE * sizeof(Boids::UpdateBoidData) ||
        newLength > MAX_BOIDS_PER_PHONE * sizeof(Boids::NewBoidData)) {
      throw std::range_error("Invalid reference payload lengths");
    }
    const auto updates = copyReferenceBuffer(reinterpret_cast<const std::byte *>(hostBoidUpdatePackets[phone]), updateLength);
    const auto newBoids = copyReferenceBuffer(reinterpret_cast<const std::byte *>(hostBoidNewPackets[phone]), newLength);
    const auto wire = Boids::serializeNetworkPacket(request.sequence,
      Boids::makePacketCameraData(wireCamera.position, wireCamera.projMat), updates, newBoids);
    Boids::writeNetworkReference(request, MAX_BOIDS_PER_PHONE, actualCamera.projMat, wire, rows);
    printf("R3 reference saved: camera %u sequence %u, %zu active slots\n",
      phone, request.sequence, rows.size());
  }
}
#endif

void Boids::networkPacketCreationLoop() {
#if DISTRIBUOCEAN_ENABLE_NETWORK
  using Clock = std::chrono::steady_clock;
  const auto packetInterval = std::chrono::duration_cast<Clock::duration>(
    std::chrono::duration<double>(NETWORK_UPDATE_INTERVAL_SECONDS));
  auto nextPacketTime = Clock::now();
  std::optional<NetworkReferenceRequest> reference;
  if (networkHostEnabled()) {
    try {
      reference = networkReferenceRequest();
      if (reference && reference->cameraIndex >= networkPhoneCount) {
        throw std::range_error("Reference camera is outside the virtual camera array");
      }
    } catch (const std::exception &error) {
      fprintf(stderr, "R3 reference disabled: %s\n", error.what());
      reference.reset();
    }
  }
#endif
  while (true) {
#if DISTRIBUOCEAN_ENABLE_NETWORK
    if (networkHostEnabled()) {
      std::this_thread::sleep_until(nextPacketTime);
    }
#endif
    std::vector<CameraCullData> cameras;
    std::unique_ptr<bool[]> cameraChanged;
    uint32_t phoneCount = 0;

    // wait until ready for next packet
    {
        std::lock_guard<std::mutex> lock(ready_request_network_packet_lock);
        if (stop_network_packet_creation_loop) {
          return;
        }
        ready_request_network_packet = true;
    }
    ready_create_network_packet_semaphore.acquire();
    if (stop_network_packet_creation_loop) {
      return;
    }

#if DISTRIBUOCEAN_ENABLE_NETWORK
    nextPacketTime = Clock::now() + packetInterval;
#endif
    cameras = std::move(queuedNetworkCameras);
    phoneCount = queuedNetworkPhoneCount;
    cameraChanged = std::move(queuedNetworkCameraChanged);

    cullBoidsByCameras(cameras.data(), cameraChanged.get(), phoneCount);
    if (stop_network_packet_creation_loop) {
#if DEBUG_PAUSE_SIMULATION_FOR_NETWORK
      network_packet_build_done.release();
#endif
      return;
    }
#if DEBUG_MODE
    completedNetworkPackets.fetch_add(1, std::memory_order_relaxed);
#endif
#if DISTRIBUOCEAN_ENABLE_NETWORK
    if (reference && reference->sequence == networkEpoch - 1) {
      try {
        if (reference->cameraIndex >= phoneCount || !networkHostWantsCamera(reference->cameraIndex)) {
          throw std::runtime_error("Reference camera has no active network client");
        }
        captureNetworkReference(*reference, cameras[reference->cameraIndex]);
      } catch (const std::exception &error) {
        fprintf(stderr, "R3 reference capture failed: %s\n", error.what());
      }
      reference.reset();
    }
#endif
    network_packet_request_outstanding.store(false, std::memory_order_release);

    // Wait for the prior packet to finish sending before reusing host packet buffers.
    if (network_data_done_sending_latch != nullptr) {
      network_data_done_sending_latch->wait();
      if (stop_network_packet_creation_loop) {
#if DEBUG_PAUSE_SIMULATION_FOR_NETWORK
        network_packet_build_done.release();
#endif
        return;
      }
    }
#if DISTRIBUOCEAN_ENABLE_NETWORK
    if (networkHostEnabled()) {
      hostPacketCameras = std::move(cameras);
      hostPacketSequence = networkEpoch - 1;
    }
#endif
    cudaMemcpyAsync(host_phone_update_payload_lengths, dev_phoneUpdatePayloadLengths,
      phoneCount * sizeof(uint32_t), cudaMemcpyDeviceToHost, network_stream);
    cudaMemcpyAsync(host_phone_new_payload_lengths, dev_phoneNewPayloadLengths,
      phoneCount * sizeof(uint32_t), cudaMemcpyDeviceToHost, network_stream);

    cudaEventRecord(phone_packet_sizes_ready_event, network_stream);
    cudaEventSynchronize(phone_packet_sizes_ready_event);
#if DEBUG_PACKET_LENGTHS
    uint64_t totalUpdatePayloadBytes = 0;
    uint64_t totalNewPayloadBytes = 0;
    for (uint32_t phone = 0; phone < phoneCount; ++phone) {
      totalUpdatePayloadBytes += host_phone_update_payload_lengths[phone];
      totalNewPayloadBytes += host_phone_new_payload_lengths[phone];
    }
    printf("All phone payloads: %llu update bytes + %llu new bytes = %llu bytes (including update-slot gaps)\n",
      static_cast<unsigned long long>(totalUpdatePayloadBytes),
      static_cast<unsigned long long>(totalNewPayloadBytes),
      static_cast<unsigned long long>(totalUpdatePayloadBytes + totalNewPayloadBytes));
#endif
    for (uint32_t phone = 0; phone < phoneCount; ++phone) {
      cudaMemcpyAsync(host_phone_update_packets[phone], hostBoidUpdatePackets[phone],
        host_phone_update_payload_lengths[phone] * sizeof(uint8_t), cudaMemcpyDeviceToHost,
        network_stream);
      cudaMemcpyAsync(host_phone_new_packets[phone], hostBoidNewPackets[phone],
        host_phone_new_payload_lengths[phone] * sizeof(uint8_t), cudaMemcpyDeviceToHost,
        network_stream);
    }
    cudaEventRecord(phone_packet_payloads_ready_event, network_stream);
    cudaEventSynchronize(phone_packet_payloads_ready_event);

    network_data_done_sending_latch = std::make_shared<std::latch>(phoneCount);
    for (uint32_t phone = 0; phone < phoneCount; phone++) {
        phone_packet_ready_semaphore[phone]->release();
    }
#if DEBUG_PAUSE_SIMULATION_FOR_NETWORK
    network_packet_build_done.release();
#endif
  }
}

void Boids::phoneNetworkSendLoop(int phone_idx) {
  while (true) {
    phone_packet_ready_semaphore[phone_idx]->acquire();
    if (stop_phone_packet_send_loop) {
      return;
    }
    const auto sendingLatch = network_data_done_sending_latch;

    Boids::UpdateBoidData *updatePacket = host_phone_update_packets[phone_idx];
    Boids::NewBoidData *newPacket = host_phone_new_packets[phone_idx];
    const uint32_t updatePacketBytes = host_phone_update_payload_lengths[phone_idx];
    const uint32_t newPacketBytes = host_phone_new_payload_lengths[phone_idx];

#if DISTRIBUOCEAN_ENABLE_NETWORK
    if (networkHostEnabled()) {
      if (networkHostWantsCamera(phone_idx)) {
        const auto &camera = hostPacketCameras[phone_idx];
        submitNetworkPacket(phone_idx, hostPacketSequence,
          makePacketCameraData(camera.position, camera.projMat),
          std::span<const std::byte>(reinterpret_cast<const std::byte *>(updatePacket), updatePacketBytes),
          std::span<const std::byte>(reinterpret_cast<const std::byte *>(newPacket), newPacketBytes));
      }
    }
#else
    {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
#endif

    sendingLatch->count_down();
  }
}
