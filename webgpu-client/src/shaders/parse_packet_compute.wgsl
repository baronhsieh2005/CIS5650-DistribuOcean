const NETWORK_COMPRESS_POS_SCALAR: f32 = 1.0 / 1024.0;
const UPDATE_BOID_FREE_COMPONENT: i32 = -1;
const NEW_BOID_POLAR_ENCODING_BIT: u32 = 0x8000u;
const NEW_BOID_SLOT_MASK: u32 = 0x7fffu;
const U8_MAX: f32 = 255.0;
const U16_MAX: f32 = 65535.0;
const PI: f32 = 3.14159265358979323846;
const TWO_PI: f32 = 6.28318530717958647692;
const NETWORK_MIN_NORMAL_FLOAT: f32 = 1.1754943508222875e-38;
const NETWORK_SAFE_FLOAT_MAGNITUDE: f32 = 8.5070586659632215e37;

// Must agree with NetworkBoidState's 64-byte readback layout. The last word is
// written by this shader every packet so mixed TS/WGSL builds fail explicitly.
const NETWORK_DECODE_LAYOUT_TAG: u32 = 0x494e4933u;
const NETWORK_GPU_RECORD_TAG_BIT: u32 = 0x8000u;
struct NetworkDecodeStatus {
  flags: atomic<u32>,
  rejectedUpdates: atomic<u32>,
  rejectedNewBoids: atomic<u32>,
  firstInvalidSlot: atomic<u32>,
  sampledRecordIndex: u32,
  sampledModeAndSlot: u32,
  sampledUpdateCount: u32,
  sampledSlotCapacity: u32,
  sampledNewCount: u32,
  sampledSequence: u32,
  sampledSlot: u32,
  sampledFlag: u32,
  sampledStream: u32,
  sampledWord0: u32,
  sampledWord1: u32,
  layoutTag: u32,
};

struct UpdateBoidData {
  posDeltaX: i32,
  posDeltaY: i32,
  posDeltaZ: i32,
};

struct ViewPositionEncoding {
  xPos: u32,
  yPos: u32,
  depth: u32,
};

struct PolarPositionEncoding {
  azimuth: u32,
  elevation: u32,
  radialDepth: u32,
};

struct NewBoidData {
  modeAndSlot: u32,
  view: ViewPositionEncoding,
  polar: PolarPositionEncoding,
};

struct PacketUniforms {
  updateCount: u32,
  newCount: u32,
  slotCapacity: u32,
  sequence: u32,
  cameraPositionAndMaxDepth: vec4<f32>,
  inverseProjView: mat4x4<f32>,
};

@group(0) @binding(0) var<storage, read_write> previousState: array<NetworkBoidState>;
@group(0) @binding(1) var<storage, read_write> nextState: array<NetworkBoidState>;
// Six-byte wire records are staged as eight-byte GPU records by TypeScript.
// x contains wire bytes 0..3; y contains bytes 4..5 and a high-half index tag.
// Direct array indexing avoids the phone's incorrect packed-byte address path.
@group(0) @binding(2) var<storage, read> packedUpdates: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> packedNewBoids: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> newBoidMap: array<u32>;
@group(0) @binding(5) var<uniform> packet: PacketUniforms;
@group(0) @binding(6) var<storage, read_write> decodeStatus: NetworkDecodeStatus;

fn finiteNetworkVec3(value: vec3<f32>) -> bool {
  return all((bitcast<vec3<u32>>(value) & vec3u(0x7f800000u)) != vec3u(0x7f800000u));
}

fn finiteNetworkVec4(value: vec4<f32>) -> bool {
  return all((bitcast<vec4<u32>>(value) & vec4u(0x7f800000u)) != vec4u(0x7f800000u));
}

fn clearNetworkSlot(slot: u32) {
  nextState[slot].positionAndActive = vec4f(0.0);
  nextState[slot].orientationQuat = vec4f(0.0);
  newBoidMap[slot] = 0u;
}

fn rejectNetworkRecord(recordIndex: u32, slot: u32, flag: u32, isNew: bool, raw: vec2<u32>) {
  // All rejection flags are nonzero. The first atomic OR elects one writer
  // across both passes, so a sample never combines fields from two records.
  let priorFlags = atomicOr(&decodeStatus.flags, flag);
  atomicMin(&decodeStatus.firstInvalidSlot, slot);
  if (isNew) {
    atomicAdd(&decodeStatus.rejectedNewBoids, 1u);
  } else {
    atomicAdd(&decodeStatus.rejectedUpdates, 1u);
  }
  if (priorFlags == 0u) {
    decodeStatus.sampledRecordIndex = recordIndex;
    decodeStatus.sampledModeAndSlot = raw.x & 0xffffu;
    decodeStatus.sampledUpdateCount = packet.updateCount;
    decodeStatus.sampledSlotCapacity = packet.slotCapacity;
    decodeStatus.sampledNewCount = packet.newCount;
    decodeStatus.sampledSequence = packet.sequence;
    decodeStatus.sampledSlot = slot;
    decodeStatus.sampledFlag = flag;
    decodeStatus.sampledStream = select(0u, 1u, isNew);
    decodeStatus.sampledWord0 = raw.x;
    decodeStatus.sampledWord1 = raw.y;
  }
}

fn validNetworkRecordIdentity(raw: vec2<u32>, recordIndex: u32) -> bool {
  // The nonzero marker also rejects an unexpected all-zero read at index zero.
  return (raw.y >> 16u) == (NETWORK_GPU_RECORD_TAG_BIT | recordIndex);
}

fn signExtendI16(value: u32) -> i32 {
  if ((value & 0x8000u) != 0u) {
    return i32(value) - 65536;
  }
  return i32(value);
}

fn loadUpdateBoidData(raw: vec2<u32>) -> UpdateBoidData {
  return UpdateBoidData(
    signExtendI16(raw.x & 0xffffu),
    signExtendI16(raw.x >> 16u),
    signExtendI16(raw.y & 0xffffu),
  );
}

fn loadNewBoidData(raw: vec2<u32>) -> NewBoidData {
  let modeAndSlot = raw.x & 0xffffu;
  let firstComponent = (raw.x >> 16u) & 0xffu;
  let secondComponent = raw.x >> 24u;
  let depth = raw.y & 0xffffu;
  return NewBoidData(
    modeAndSlot,
    ViewPositionEncoding(firstComponent, secondComponent, depth),
    PolarPositionEncoding(firstComponent, secondComponent, depth),
  );
}

fn decodedDepth(encodedDepth: u32) -> f32 {
  return (f32(encodedDepth) / U16_MAX) * packet.cameraPositionAndMaxDepth.w;
}

@compute @workgroup_size(256)
fn copyNextToPrevious(@builtin(global_invocation_id) gid: vec3<u32>) {
  let slot = gid.x;
  if (slot == 0u) {
    decodeStatus.layoutTag = NETWORK_DECODE_LAYOUT_TAG;
  }
  if (slot >= packet.slotCapacity) {
    return;
  }

  previousState[slot] = nextState[slot];
  if (slot >= packet.updateCount) {
    clearNetworkSlot(slot);
  }
}

@compute @workgroup_size(256)
fn applyUpdates(@builtin(global_invocation_id) gid: vec3<u32>) {
  let slot = gid.x;
  if (slot >= packet.updateCount) {
    return;
  }

  let raw = packedUpdates[slot];
  if (!validNetworkRecordIdentity(raw, slot)) {
    clearNetworkSlot(slot);
    rejectNetworkRecord(slot, slot, 64u, false, raw);
    return;
  }

  // Retain the prior generation's new bit until this slot's first following update.
  // Every processed slot clears it before any early return; applyNewBoids sets this generation's bits.
  let wasNew = newBoidMap[slot] != 0u;
  newBoidMap[slot] = 0u;
  let updateData = loadUpdateBoidData(raw);
  if (updateData.posDeltaX == UPDATE_BOID_FREE_COMPONENT &&
      updateData.posDeltaY == UPDATE_BOID_FREE_COMPONENT &&
      updateData.posDeltaZ == UPDATE_BOID_FREE_COMPONENT) {
    clearNetworkSlot(slot);
    return;
  }

  // Only a successful absolute initialization may activate a slot. Even a zero
  // delta is invalid for an inactive slot; it must not create a boid at zero.
  let prior = nextState[slot].positionAndActive;
  if (prior.w != 1.0) {
    clearNetworkSlot(slot);
    rejectNetworkRecord(slot, slot, 1u, false, raw);
    return;
  }
  if (!finiteNetworkVec3(prior.xyz) || any(abs(prior.xyz) > vec3f(NETWORK_SAFE_FLOAT_MAGNITUDE))) {
    clearNetworkSlot(slot);
    rejectNetworkRecord(slot, slot, 2u, false, raw);
    return;
  }
  let delta = vec3f(f32(updateData.posDeltaX), f32(updateData.posDeltaY),
    f32(updateData.posDeltaZ)) * NETWORK_COMPRESS_POS_SCALAR;
  let position = prior.xyz + delta;
  if (!finiteNetworkVec3(position)) {
    clearNetworkSlot(slot);
    rejectNetworkRecord(slot, slot, 2u, false, raw);
    return;
  }
  nextState[slot].positionAndActive = vec4f(position, prior.w);
  // Position correction always applies. It is not necessarily a reliable heading measurement.
  let components = vec3i(updateData.posDeltaX, updateData.posDeltaY, updateData.posDeltaZ);
  let atRail = any(components == vec3i(-32768)) || any(components == vec3i(32767));
  let deadband = NETWORK_HEADING_DEADBAND_STEPS * NETWORK_COMPRESS_POS_SCALAR;
  if (!wasNew && !atRail && dot(delta, delta) > deadband * deadband) {
    nextState[slot].orientationQuat = transportNetworkOrientation(nextState[slot].orientationQuat, delta);
  }
}

@compute @workgroup_size(256)
fn applyNewBoids(@builtin(global_invocation_id) gid: vec3<u32>) {
  let recordIndex = gid.x;
  if (recordIndex >= packet.newCount) {
    return;
  }

  let raw = packedNewBoids[recordIndex];
  let newBoid = loadNewBoidData(raw);
  let slot = newBoid.modeAndSlot & NEW_BOID_SLOT_MASK;
  if (!validNetworkRecordIdentity(raw, recordIndex)) {
    rejectNetworkRecord(recordIndex, slot, 64u, true, raw);
    return;
  }
  if (slot >= packet.slotCapacity || slot >= packet.updateCount) {
    rejectNetworkRecord(recordIndex, slot, 32u, true, raw);
    return;
  }

  // A failed replacement must retain neither an old occupant nor an active zero
  // placeholder. Prepare in locals and commit the new identity only at the end.
  clearNetworkSlot(slot);

  let cameraPosition = packet.cameraPositionAndMaxDepth.xyz;
  if (!finiteNetworkVec4(packet.cameraPositionAndMaxDepth) ||
      !(packet.cameraPositionAndMaxDepth.w > 0.0) ||
      !finiteNetworkVec4(packet.inverseProjView[0]) ||
      !finiteNetworkVec4(packet.inverseProjView[1]) ||
      !finiteNetworkVec4(packet.inverseProjView[2]) ||
      !finiteNetworkVec4(packet.inverseProjView[3])) {
    rejectNetworkRecord(recordIndex, slot, 4u, true, raw);
    return;
  }
  let depth = decodedDepth(newBoid.view.depth);
  var position: vec3<f32>;
  if (newBoid.view.depth == 0u) {
    // A zero radial distance has a unique valid position, including world origin.
    // It does not require an arbitrary direction or a nondegenerate camera ray.
    position = cameraPosition;
  } else if ((newBoid.modeAndSlot & NEW_BOID_POLAR_ENCODING_BIT) != 0u) {
    let azimuth = f32(newBoid.polar.azimuth) * TWO_PI / U8_MAX;
    let elevation = f32(newBoid.polar.elevation) * PI / U8_MAX - PI * 0.5;
    let cosElevation = cos(elevation);
    let direction = vec3<f32>(cosElevation * cos(azimuth),
      cosElevation * sin(azimuth), sin(elevation));
    position = cameraPosition + direction * depth;
  } else {
    let ndcX = f32(newBoid.view.xPos) * 2.0 / U8_MAX - 1.0;
    let ndcY = f32(newBoid.view.yPos) * 2.0 / U8_MAX - 1.0;
    let farPointHomogeneous = packet.inverseProjView * vec4<f32>(ndcX, ndcY, 1.0, 1.0);
    if (!finiteNetworkVec4(farPointHomogeneous) ||
        !(abs(farPointHomogeneous.w) >= NETWORK_MIN_NORMAL_FLOAT)) {
      rejectNetworkRecord(recordIndex, slot, 8u, true, raw);
      return;
    }
    // normalize(h.xyz / h.w - camera) == normalize(h.xyz - camera*h.w)*sign(h.w).
    // Avoid a huge Cartesian far point and scale before dot/normalization. Keep
    // finite-far semantics; a point at infinity is not a supported host encoding.
    let ray = farPointHomogeneous.xyz - cameraPosition * farPointHomogeneous.w;
    let rayScale = max(max(abs(ray.x), abs(ray.y)), abs(ray.z));
    if (!finiteNetworkVec3(ray) || !(rayScale >= NETWORK_MIN_NORMAL_FLOAT)) {
      rejectNetworkRecord(recordIndex, slot, 8u, true, raw);
      return;
    }
    let scaledRay = ray / rayScale;
    let direction = scaledRay * inverseSqrt(dot(scaledRay, scaledRay)) * sign(farPointHomogeneous.w);
    position = cameraPosition + direction * depth;
  }

  if (!finiteNetworkVec3(position) || any(abs(position) > vec3f(NETWORK_SAFE_FLOAT_MAGNITUDE))) {
    rejectNetworkRecord(recordIndex, slot, 16u, true, raw);
    return;
  }

  // This is the only inactive -> active transition in the packet decoder.
  nextState[slot].positionAndActive = vec4f(position, 1.0);
  newBoidMap[slot] = 1u;
}
