import { NetworkPacket, NEW_BOID_SLOT_MASK, PACKED_NEW_BOID_BYTES, PACKED_UPDATE_BOID_BYTES, } from '../network/cudaPacket';
import { makeBuffer } from '../utils/gpu';

const BOID_STATE_BYTES = 32;
const PACKET_UNIFORM_BYTES = 96;
const DEFAULT_WORKGROUP_SIZE = 256;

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
  private readonly bindGroup: GPUBindGroup;
  private readonly slotCapacity: number;
  private readonly workgroupSize: number;
  private pipelines: NetworkPacketComputePipelines | undefined;
  private lastSequence = -1;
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

    const allocate = (label: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer => {
      const buffer = makeBuffer(device, label, size, usage);
      this.buffers.push(buffer);
      return buffer;
    };
    try {
      const stateUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX |
        GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
      const packetUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
      this.previousStateBuffer = allocate('network previous state', slotCapacity * BOID_STATE_BYTES, stateUsage);
      this.nextStateBuffer = allocate('network next state', slotCapacity * BOID_STATE_BYTES, stateUsage);
      this.updatePacketBuffer = allocate('network packed updates', align4(slotCapacity * PACKED_UPDATE_BOID_BYTES), packetUsage);
      this.newPacketBuffer = allocate('network packed new boids', align4(slotCapacity * PACKED_NEW_BOID_BYTES), packetUsage);
      this.newBoidMapBuffer = allocate('network new boid slot map', slotCapacity * Uint32Array.BYTES_PER_ELEMENT,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
      this.packetUniformBuffer = allocate('network packet uniforms', PACKET_UNIFORM_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);

      this.bindGroupLayout = device.createBindGroupLayout({
        label: 'network packet decode layout',
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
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

    const newRecords = new DataView(packet.newBoids.bytes.buffer,
      packet.newBoids.bytes.byteOffset, packet.newBoids.bytes.byteLength);
    for (let record = 0; record < newCount; ++record) {
      const slot = newRecords.getUint16(record * PACKED_NEW_BOID_BYTES, true) & NEW_BOID_SLOT_MASK;
      if (slot >= updateCount) {
        throw new RangeError('New boid destination lies outside the update slot prefix');
      }
    }

    // Validate direct decoder callers before camera updates or any GPU writes.
    beforeCompute?.();

    writePaddedBytes(this.device, this.updatePacketBuffer, packet.update.bytes);
    writePaddedBytes(this.device, this.newPacketBuffer, packet.newBoids.bytes);
    this.device.queue.writeBuffer(this.packetUniformBuffer, 0, makePacketUniforms(this.slotCapacity, updateCount, newCount, packet));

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

    afterCompute?.(encoder, updateCount);
    this.device.queue.submit([encoder.finish()]);
    this.lastSequence = sequence;
    this.failed = false;
    return updateCount;
  }
}

function align4(byteLength: number): number {
  return (byteLength + 3) & ~3;
}

function writePaddedBytes(device: GPUDevice, buffer: GPUBuffer, bytes: Uint8Array): void {
  const padded = new Uint8Array(align4(bytes.byteLength));
  padded.set(bytes);
  device.queue.writeBuffer(buffer, 0, padded);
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
