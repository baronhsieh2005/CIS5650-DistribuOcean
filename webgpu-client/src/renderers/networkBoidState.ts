import { NEW_BOID_SLOT_MASK, PACKED_NEW_BOID_BYTES, PACKED_UPDATE_BOID_BYTES, UPDATE_BOID_FREE_COMPONENT } from '../network/cudaPacket';
import type { NetworkPacket, PacketCameraData } from '../network/cudaPacket';
import { makeBuffer } from '../utils/gpu';

const BOID_STATE_BYTES = 32;
const PACKET_UNIFORM_BYTES = 96;
const DEFAULT_WORKGROUP_SIZE = 256;
// The wire stays at six bytes. GPU records have an explicit eight-byte stride
// (vec2<u32>) and use the spare high halfword for a checked record index.
const GPU_PACKET_RECORD_BYTES = 8;
const GPU_RECORD_TAG_BIT = 0x8000;
const DECODE_STATUS_BYTES = 64;
const DECODE_LAYOUT_TAG = 0x494e4933;
const DECODE_AUDIT_BUILD = 'initialization-aligned-records-v3';
const EMPTY_DECODE_STATUS = new Uint32Array(DECODE_STATUS_BYTES / 4);
EMPTY_DECODE_STATUS[3] = 0xffffffff;
EMPTY_DECODE_STATUS[4] = 0xffffffff;
// Leave arithmetic headroom for the shader's matrix products and camera offset.
const SAFE_FLOAT32_MAGNITUDE = 3.4028234663852886e38 / 4;

interface PendingDecodeInputs {
  readonly sequence: number;
  readonly updateCount: number;
  readonly newCount: number;
  readonly maxNewSlot: number | null;
  readonly updates: Uint8Array;
  readonly newBoids: Uint8Array;
  readonly uniforms: ArrayBuffer;
}

export interface NetworkPacketComputePipelines {
  copyNextToPrevious: GPUComputePipeline;
  applyUpdates: GPUComputePipeline;
  applyNewBoids: GPUComputePipeline;
}

export interface NetworkBoidBuffers {
  readonly previousState: GPUBuffer;
  readonly nextState: GPUBuffer;
  readonly newBoidMap: GPUBuffer;
}

export class NetworkBoidState {
  readonly bindGroupLayout: GPUBindGroupLayout;
  readonly pipelineLayout: GPUPipelineLayout;

  private readonly device: GPUDevice;
  private readonly previousStateBuffer: GPUBuffer;
  private readonly nextStateBuffer: GPUBuffer;
  private readonly updatePacketBuffer: GPUBuffer;
  private readonly newPacketBuffer: GPUBuffer;
  private readonly newBoidMapBuffer: GPUBuffer;
  private readonly packetUniformBuffer: GPUBuffer;
  private readonly decodeStatusBuffer: GPUBuffer;
  private readonly decodeStatusReadback: GPUBuffer;
  private readonly newDestinations: Uint8Array;
  private readonly updateUploadWords: Uint32Array<ArrayBuffer>;
  private readonly newUploadWords: Uint32Array<ArrayBuffer>;
  private readonly bindGroup: GPUBindGroup;
  private readonly slotCapacity: number;
  private readonly workgroupSize: number;
  private pipelines: NetworkPacketComputePipelines | undefined;
  private lastSequence = -1;
  private pendingSequence: number | undefined;
  private pendingInputs: PendingDecodeInputs | undefined;
  private validation: Promise<void> | undefined;
  private failed = false;
  private destroyed = false;
  private readonly buffers: GPUBuffer[] = [];

  constructor(device: GPUDevice, slotCapacity = 30_000, workgroupSize = DEFAULT_WORKGROUP_SIZE) {
    if (!Number.isInteger(slotCapacity) || slotCapacity <= 0 || slotCapacity > 0x7fff) {
      throw new RangeError('Network boid slot capacity must be in [1, 32767]');
    }
    if (workgroupSize !== DEFAULT_WORKGROUP_SIZE) {
      throw new RangeError('Network decode workgroup size must match the shader');
    }
    this.device = device;
    this.slotCapacity = slotCapacity;
    this.workgroupSize = workgroupSize;
    this.newDestinations = new Uint8Array(slotCapacity);
    // Reuse staging storage. The pending-validation gate prevents another packet
    // from overwriting these bytes before acceptance or a failure audit finishes.
    this.updateUploadWords = new Uint32Array(slotCapacity * 2);
    this.newUploadWords = new Uint32Array(slotCapacity * 2);

    const allocate = (label: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer => {
      const buffer = makeBuffer(device, label, size, usage);
      this.buffers.push(buffer);
      return buffer;
    };
    try {
      const stateUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX |
        GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
      // COPY_SRC is used only after a rejected packet to audit actual GPU inputs.
      const packetUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      this.previousStateBuffer = allocate('network previous state', slotCapacity * BOID_STATE_BYTES, stateUsage);
      this.nextStateBuffer = allocate('network next state', slotCapacity * BOID_STATE_BYTES, stateUsage);
      this.updatePacketBuffer = allocate('network packed updates', slotCapacity * GPU_PACKET_RECORD_BYTES, packetUsage);
      this.newPacketBuffer = allocate('network packed new boids', slotCapacity * GPU_PACKET_RECORD_BYTES, packetUsage);
      this.newBoidMapBuffer = allocate('network new boid slot map', slotCapacity * Uint32Array.BYTES_PER_ELEMENT,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
      this.packetUniformBuffer = allocate('network packet uniforms', PACKET_UNIFORM_BYTES,
        GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
      this.decodeStatusBuffer = allocate('network decode status', DECODE_STATUS_BYTES,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
      this.decodeStatusReadback = allocate('network decode status readback', DECODE_STATUS_BYTES,
        GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);

      this.bindGroupLayout = device.createBindGroupLayout({
        label: 'network packet decode layout',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
      });
      this.pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.bindGroupLayout] });
      this.bindGroup = device.createBindGroup({
        label: 'network packet decode bind group',
        layout: this.bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: this.previousStateBuffer } },
          { binding: 1, resource: { buffer: this.nextStateBuffer } },
          { binding: 2, resource: { buffer: this.updatePacketBuffer } },
          { binding: 3, resource: { buffer: this.newPacketBuffer } },
          { binding: 4, resource: { buffer: this.newBoidMapBuffer } },
          { binding: 5, resource: { buffer: this.packetUniformBuffer } },
          { binding: 6, resource: { buffer: this.decodeStatusBuffer } },
        ],
      });
    } catch (error) {
      this.destroy();
      throw error;
    }
  }

  setComputePipelines(pipelines: NetworkPacketComputePipelines): void {
    this.pipelines = pipelines;
  }

  get previousState(): GPUBuffer { return this.previousStateBuffer; }
  get nextState(): GPUBuffer { return this.nextStateBuffer; }
  get newBoidMap(): GPUBuffer { return this.newBoidMapBuffer; }

  invalidate(): void {
    this.failed = true;
  }

  validateDecode(): Promise<void> {
    if (this.destroyed) return Promise.reject(new Error('Network boid state has been destroyed'));
    if (this.failed) return Promise.reject(new Error('Network boid state requires a fresh session'));
    if (this.validation) return this.validation;
    if (this.pendingSequence === undefined) {
      return Promise.reject(new Error('No network packet is awaiting initialization validation'));
    }
    const sequence = this.pendingSequence;
    this.validation = this.readDecodeStatus(sequence);
    return this.validation;
  }

  private async readDecodeStatus(sequence: number): Promise<void> {
    let mapped = false;
    try {
      await this.decodeStatusReadback.mapAsync(GPUMapMode.READ);
      mapped = true;
      const status = new Uint32Array(this.decodeStatusReadback.getMappedRange().slice(0));
      this.decodeStatusReadback.unmap();
      mapped = false;
      const [flags, rejectedUpdates, rejectedNewBoids, firstInvalidSlot] = status;
      const layoutMatches = status[15] === DECODE_LAYOUT_TAG;
      if (!layoutMatches || flags !== 0 || rejectedUpdates !== 0 || rejectedNewBoids !== 0 || firstInvalidSlot !== 0xffffffff) {
        this.failed = true;
        const reasons = [
          [1, 'update without an initialized baseline'],
          [2, 'invalid existing/update position'],
          [4, 'invalid absolute-position camera'],
          [8, 'invalid absolute-position ray'],
          [16, 'invalid absolute position'],
          [32, 'absolute destination outside update prefix'],
          [64, 'GPU record identity mismatch'],
        ] as const;
        const description = [
          ...(!layoutMatches ? ['decoder shader/layout witness mismatch'] : []),
          ...reasons.filter(([bit]) => (flags & bit) !== 0).map(([, reason]) => reason),
        ].join(', ');
        // Evidence collection must never replace the original rejection, nor
        // allow an invalid generation to be acknowledged or published.
        let audit: Record<string, unknown>;
        try { audit = await this.auditRejectedInputs(status); }
        catch (error) {
          audit = { build: DECODE_AUDIT_BUILD, classification: 'input-readback-unavailable',
            status: Array.from(status), readbackError: error instanceof Error ? error.message : String(error) };
        }
        const failure = new Error(`Network packet ${sequence} initialization failed: ${description || 'invalid decoder status'}; ` +
          `lowest affected slot ${firstInvalidSlot}; rejected updates=${rejectedUpdates}, rejected new boids=${rejectedNewBoids}, flags=${flags}; ` +
          `input-audit=${JSON.stringify(audit)}`);
        // The message is retained by the existing S1 download even after the
        // stage is destroyed; callers can also inspect the structured property.
        Object.assign(failure, { networkDecodeAudit: audit });
        throw failure;
      }
    } catch (error) {
      this.failed = true;
      throw error;
    } finally {
      if (mapped) this.decodeStatusReadback.unmap();
      this.pendingSequence = undefined;
      this.pendingInputs = undefined;
    }
  }

  private async auditRejectedInputs(status: Uint32Array): Promise<Record<string, unknown>> {
    const inputs = this.pendingInputs;
    if (!inputs) throw new Error('Validated packet upload snapshots are unavailable');
    const newOffset = PACKET_UNIFORM_BYTES + inputs.updates.byteLength;
    const byteLength = newOffset + inputs.newBoids.byteLength;
    let readback: GPUBuffer | undefined;
    let mapped = false;
    let submissionError: unknown;
    const device = this.device;
    // These commands occur after the normal submission's error scopes closed.
    // Keep their own scopes synchronous so XR submissions cannot enter them.
    device.pushErrorScope('internal');
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    try {
      readback = makeBuffer(device, 'network rejected input readback', byteLength,
        GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
      const encoder = device.createCommandEncoder({ label: 'audit rejected network inputs' });
      encoder.copyBufferToBuffer(this.packetUniformBuffer, 0, readback, 0, PACKET_UNIFORM_BYTES);
      if (inputs.updates.byteLength > 0) {
        encoder.copyBufferToBuffer(this.updatePacketBuffer, 0, readback, PACKET_UNIFORM_BYTES, inputs.updates.byteLength);
      }
      if (inputs.newBoids.byteLength > 0) {
        encoder.copyBufferToBuffer(this.newPacketBuffer, 0, readback, newOffset, inputs.newBoids.byteLength);
      }
      device.queue.submit([encoder.finish()]);
    } catch (error) { submissionError = error; }
    const scopes = [device.popErrorScope(), device.popErrorScope(), device.popErrorScope()];
    try {
      const scopeResults = await Promise.allSettled(scopes);
      if (submissionError !== undefined) throw submissionError;
      for (const result of scopeResults) {
        if (result.status === 'rejected') throw result.reason;
        if (result.value) throw new Error(`WebGPU input audit: ${result.value.message}`);
      }
      if (!readback) throw new Error('Could not allocate rejected-input readback');
      await readback.mapAsync(GPUMapMode.READ);
      mapped = true;
      const copied = new Uint8Array(readback.getMappedRange().slice(0));
      const uniformBytes = copied.subarray(0, PACKET_UNIFORM_BYTES);
      const updateBytes = copied.subarray(PACKET_UNIFORM_BYTES, newOffset);
      const newBytes = copied.subarray(newOffset);
      const upload = {
        uniforms: compareInputBytes(new Uint8Array(inputs.uniforms), uniformBytes),
        updates: compareInputBytes(inputs.updates, updateBytes),
        newBoids: compareInputBytes(inputs.newBoids, newBytes),
      };
      const uniformWords = new DataView(uniformBytes.buffer, uniformBytes.byteOffset, uniformBytes.byteLength);
      const copiedCounts = { updates: uniformWords.getUint32(0, true), newBoids: uniformWords.getUint32(4, true),
        capacity: uniformWords.getUint32(8, true), sequence: uniformWords.getUint32(12, true) };
      const sampledNew = status[12] === 1;
      const sampledCpuBytes = sampledNew ? inputs.newBoids : inputs.updates;
      const sampledCopiedBytes = sampledNew ? newBytes : updateBytes;
      const sampledCount = sampledNew ? inputs.newCount : inputs.updateCount;
      const sample = status[1] === 0 && status[2] === 0 ? null : {
        record: status[4], modeAndSlot: status[5], slot: status[10], flag: status[11],
        updates: status[6], capacity: status[7], newBoids: status[8], sequence: status[9],
        stream: status[12] > 1 ? 'unknown' : sampledNew ? 'newBoids' : 'updates',
        words: [status[13], status[14]],
        recordTag: status[14] >>> 16,
        expectedRecordTag: GPU_RECORD_TAG_BIT | status[4],
        // For an update stream these low-half fields describe delta X, not a destination.
        cpuModeAndSlot: readRecordMode(sampledCpuBytes, status[4], sampledCount),
        copiedModeAndSlot: readRecordMode(sampledCopiedBytes, status[4], sampledCount),
        cpuWords: readRecordWords(sampledCpuBytes, status[4], sampledCount),
        copiedWords: readRecordWords(sampledCopiedBytes, status[4], sampledCount),
      };
      let classification = 'record-validation-rejected';
      if (status[15] !== DECODE_LAYOUT_TAG) classification = 'decoder-layout-witness-mismatch';
      else if (Object.values(upload).some(value => !value.matches)) classification = 'gpu-input-readback-mismatch';
      else if (sample) {
        if (sample.updates !== inputs.updateCount || sample.newBoids !== inputs.newCount ||
            sample.capacity !== this.slotCapacity || sample.sequence !== inputs.sequence) {
          classification = 'shader-counts-disagree';
        } else if (sample.stream === 'unknown' || sample.record >= sampledCount) classification = 'shader-record-index-out-of-range';
        else if (sample.recordTag !== sample.expectedRecordTag) classification = 'gpu-record-identity-mismatch';
        else if (sample.cpuWords?.some((word, index) => word !== sample.words[index])) {
          classification = 'shader-record-read-mismatch';
        } else if (sample.modeAndSlot !== sample.cpuModeAndSlot ||
            sample.slot !== (sampledNew ? ((sample.cpuModeAndSlot ?? 0) & NEW_BOID_SLOT_MASK) : sample.record)) {
          classification = 'shader-record-interpretation-mismatch';
        } else if (sample.flag === 32 && sample.slot < inputs.updateCount && sample.slot < this.slotCapacity) {
          classification = 'shader-rejection-contradicts-validated-input';
        }
      }
      return { build: DECODE_AUDIT_BUILD, classification,
        wireRecordBytes: PACKED_NEW_BOID_BYTES, gpuRecordBytes: GPU_PACKET_RECORD_BYTES,
        cpu: { sequence: inputs.sequence, updates: inputs.updateCount, newBoids: inputs.newCount,
          capacity: this.slotCapacity, maxNewSlot: inputs.maxNewSlot },
        upload, copiedCounts, shader: sample, layoutTag: status[15] };
    } finally {
      if (mapped) readback?.unmap();
      readback?.destroy();
    }
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const buffer of this.buffers) buffer.destroy();
  }

  compute(packet: NetworkPacket, beforeCompute?: () => void,
    afterCompute?: (encoder: GPUCommandEncoder, drawBound: number) => void): number {
    if (this.destroyed) throw new Error('Network boid state has been destroyed');
    if (!this.pipelines) {
      throw new Error('Network packet compute pipelines have not been configured');
    }
    if (this.failed) {
      throw new Error('Network boid state requires a fresh session');
    }
    if (this.pendingSequence !== undefined) {
      throw new Error('The previous network packet is awaiting initialization validation');
    }
    this.failed = true;
    const sequence = packet.update.header.sequence;
    if (!Number.isInteger(sequence) || sequence > 0xffffffff ||
        sequence !== this.lastSequence + 1 || packet.newBoids.header.sequence !== sequence) {
      throw new RangeError(`Expected network packet ${this.lastSequence + 1}, received ${sequence}`);
    }

    const updateCount = packet.update.header.byteLength / PACKED_UPDATE_BOID_BYTES;
    const newCount = packet.newBoids.header.byteLength / PACKED_NEW_BOID_BYTES;
    if (!Number.isInteger(updateCount) || updateCount < 0 || updateCount > this.slotCapacity ||
        !Number.isInteger(newCount) || newCount < 0 || newCount > updateCount ||
        packet.update.header.byteLength !== packet.update.bytes.byteLength ||
        packet.newBoids.header.byteLength !== packet.newBoids.bytes.byteLength) {
      throw new RangeError('Invalid network packet record counts');
    }

    validatePacketCamera(packet.newBoids.header.camera);
    // Stage six-byte wire records into a direct-indexed GPU layout and validate
    // those exact bytes. A callback cannot change the private staged packet.
    const updateUpload = stageGpuRecords(this.updateUploadWords, packet.update.bytes, PACKED_UPDATE_BOID_BYTES);
    const newUpload = stageGpuRecords(this.newUploadWords, packet.newBoids.bytes, PACKED_NEW_BOID_BYTES);
    const uniforms = makePacketUniforms(this.slotCapacity, updateCount, newCount, packet);
    const updates = new DataView(updateUpload.buffer, updateUpload.byteOffset, updateUpload.byteLength);
    const newRecords = new DataView(newUpload.buffer, newUpload.byteOffset, newUpload.byteLength);
    let maxNewSlot: number | null = null;
    this.newDestinations.fill(0);
    for (let record = 0; record < newCount; ++record) {
      const slot = newRecords.getUint16(record * GPU_PACKET_RECORD_BYTES, true) & NEW_BOID_SLOT_MASK;
      if (slot >= updateCount) {
        throw new RangeError('New boid destination lies outside the update slot prefix');
      }
      if (this.newDestinations[slot] !== 0) {
        throw new RangeError(`Duplicate new boid destination at slot ${slot}`);
      }
      this.newDestinations[slot] = 1;
      maxNewSlot = Math.max(maxNewSlot ?? -1, slot);
      const offset = slot * GPU_PACKET_RECORD_BYTES;
      if (updates.getUint16(offset, true) !== UPDATE_BOID_FREE_COMPONENT ||
          updates.getUint16(offset + 2, true) !== UPDATE_BOID_FREE_COMPONENT ||
          updates.getUint16(offset + 4, true) !== UPDATE_BOID_FREE_COMPONENT) {
        throw new RangeError(`New boid slot ${slot} requires a same-packet free marker before absolute initialization`);
      }
    }

    // Validate direct decoder callers before camera updates or any GPU writes.
    beforeCompute?.();

    this.device.queue.writeBuffer(this.updatePacketBuffer, 0, updateUpload);
    this.device.queue.writeBuffer(this.newPacketBuffer, 0, newUpload);
    this.device.queue.writeBuffer(this.packetUniformBuffer, 0, uniforms);
    this.device.queue.writeBuffer(this.decodeStatusBuffer, 0, EMPTY_DECODE_STATUS);

    const encoder = this.device.createCommandEncoder({ label: 'network packet decode' });

    const copyPass = encoder.beginComputePass({ label: 'copy next packet state to previous state' });
    copyPass.setPipeline(this.pipelines.copyNextToPrevious);
    copyPass.setBindGroup(0, this.bindGroup);
    copyPass.dispatchWorkgroups(Math.ceil(this.slotCapacity / this.workgroupSize));
    copyPass.end();

    const updatePass = encoder.beginComputePass({ label: 'apply network boid updates' });
    updatePass.setPipeline(this.pipelines.applyUpdates);
    updatePass.setBindGroup(0, this.bindGroup);
    updatePass.dispatchWorkgroups(Math.ceil(updateCount / this.workgroupSize));
    updatePass.end();

    const newBoidPass = encoder.beginComputePass({ label: 'apply network new boids' });
    newBoidPass.setPipeline(this.pipelines.applyNewBoids);
    newBoidPass.setBindGroup(0, this.bindGroup);
    newBoidPass.dispatchWorkgroups(Math.ceil(newCount / this.workgroupSize));
    newBoidPass.end();

    encoder.copyBufferToBuffer(this.decodeStatusBuffer, 0, this.decodeStatusReadback, 0, DECODE_STATUS_BYTES);
    afterCompute?.(encoder, updateCount);
    this.device.queue.submit([encoder.finish()]);
    this.lastSequence = sequence;
    this.pendingSequence = sequence;
    this.pendingInputs = { sequence, updateCount, newCount, maxNewSlot,
      updates: updateUpload, newBoids: newUpload, uniforms };
    this.validation = undefined;
    this.failed = false;
    return updateCount;
  }
}

function validatePacketCamera(camera: PacketCameraData): void {
  const finiteFloat32 = (value: number) => Number.isFinite(value) && Number.isFinite(Math.fround(value));
  if (camera.position.length !== 3 || !camera.position.every(finiteFloat32) ||
      camera.inverseProjView.length !== 16 || !camera.inverseProjView.every(finiteFloat32) ||
      !finiteFloat32(camera.maxDepth) || !(Math.fround(camera.maxDepth) > 0)) {
    throw new RangeError('Invalid float32 absolute-position camera data');
  }
  // NDC components are in [-1, 1]. Bound every matrix row before GPU arithmetic;
  // a post-arithmetic NaN test alone is insufficient under WGSL finite-math rules.
  const matrix = camera.inverseProjView;
  const rowBounds = [0, 1, 2, 3].map(row =>
    Math.abs(matrix[row]) + Math.abs(matrix[row + 4]) + Math.abs(matrix[row + 8]) + Math.abs(matrix[row + 12]));
  if (rowBounds.some(value => value > SAFE_FLOAT32_MAGNITUDE) || camera.position.some((value, axis) =>
    Math.abs(value) + camera.maxDepth > SAFE_FLOAT32_MAGNITUDE ||
    rowBounds[axis] + Math.abs(value) * rowBounds[3] > SAFE_FLOAT32_MAGNITUDE)) {
    throw new RangeError('Absolute-position camera exceeds safe float32 arithmetic range');
  }
}

function stageGpuRecords(words: Uint32Array<ArrayBuffer>, bytes: Uint8Array, wireRecordBytes: number): Uint8Array<ArrayBuffer> {
  const wire = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const count = bytes.byteLength / wireRecordBytes;
  for (let record = 0; record < count; ++record) {
    const offset = record * wireRecordBytes;
    words[record * 2] = wire.getUint32(offset, true);
    words[record * 2 + 1] = wire.getUint16(offset + 4, true) |
      ((GPU_RECORD_TAG_BIT | record) << 16);
  }
  return new Uint8Array(words.buffer, words.byteOffset, count * GPU_PACKET_RECORD_BYTES);
}

function compareInputBytes(expected: Uint8Array, copied: Uint8Array) {
  let firstMismatch: { byte: number; cpu: number | null; gpu: number | null } | null = null;
  for (let byte = 0; byte < Math.max(expected.byteLength, copied.byteLength); ++byte) {
    if (expected[byte] !== copied[byte]) {
      firstMismatch = { byte, cpu: expected[byte] ?? null, gpu: copied[byte] ?? null };
      break;
    }
  }
  return { matches: firstMismatch === null, bytes: expected.byteLength, firstMismatch };
}

function readRecordMode(bytes: Uint8Array, record: number, count: number): number | null {
  if (record >= count || record * GPU_PACKET_RECORD_BYTES + 2 > bytes.byteLength) return null;
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint16(record * GPU_PACKET_RECORD_BYTES, true);
}

function readRecordWords(bytes: Uint8Array, record: number, count: number): number[] | null {
  const offset = record * GPU_PACKET_RECORD_BYTES;
  if (record >= count || offset + GPU_PACKET_RECORD_BYTES > bytes.byteLength) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return [view.getUint32(offset, true), view.getUint32(offset + 4, true)];
}

function makePacketUniforms(slotCapacity: number, updateCount: number, newCount: number, packet: NetworkPacket): ArrayBuffer {
  const buffer = new ArrayBuffer(PACKET_UNIFORM_BYTES);
  const uniforms = new Float32Array(buffer);
  const words = new Uint32Array(buffer);
  words[0] = updateCount;
  words[1] = newCount;
  words[2] = slotCapacity;
  words[3] = packet.update.header.sequence;
  uniforms.set(packet.newBoids.header.camera.position, 4);
  uniforms[7] = packet.newBoids.header.camera.maxDepth;
  uniforms.set(packet.newBoids.header.camera.inverseProjView, 8);
  return buffer;
}
