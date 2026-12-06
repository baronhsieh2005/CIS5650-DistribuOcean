import type { NetworkPacket } from '../network/cudaPacket';
import type { NetworkBoidState } from '../renderers/networkBoidState';
import { checkedGpuWork, createNetworkDecoder, decodeNetworkPacket } from '../renderers/networkDecoder';
import { NetworkCamera } from './networkCamera';
import { NetworkInterpolation } from './networkInterpolation';

export type NetworkDrawStatus = 'unpublished' | 'decoding' | 'empty' | 'ready' | 'failed' | 'disposed';

export interface NetworkDrawState {
    readonly status: NetworkDrawStatus;
    readonly drawBound: number;
    readonly slotCapacity: number;
    readonly completedSequence: number | null;
}

export class NetworkStage {
    private packetStatus: NetworkDrawStatus = 'unpublished';
    private completedDrawBound = 0;
    private completedSequence: number | null = null;

    get renderable(): boolean { return this.packetStatus === 'ready' || this.packetStatus === 'empty'; }
    get drawCount(): number { return this.completedDrawBound; }
    get drawState(): NetworkDrawState {
        return { status: this.packetStatus, drawBound: this.completedDrawBound, slotCapacity: this.slotCapacity,
            completedSequence: this.completedSequence };
    }

    private constructor(private readonly device: GPUDevice, readonly camera: NetworkCamera,
        readonly boids: NetworkBoidState, readonly slotCapacity: number,
        readonly interpolation: NetworkInterpolation) {}

    static async create(device: GPUDevice, slotCapacity: number, shaderSource: string,
        interpolate = true): Promise<NetworkStage> {
        const boids = await createNetworkDecoder(device, slotCapacity, shaderSource);
        return checkedGpuWork(device, async () => {
            const camera = new NetworkCamera(device);
            const interpolation = new NetworkInterpolation(device, boids, interpolate);
            return new NetworkStage(device, camera, boids, slotCapacity, interpolation);
        });
    }

    async decode(packet: NetworkPacket): Promise<void> {
        this.packetStatus = 'decoding';
        const sequence = packet.update.header.sequence;
        try {
            const drawBound = await decodeNetworkPacket(this.device, this.boids, packet, () => {
                this.camera.update(packet.newBoids.header.camera);
            });
            this.interpolation.complete(performance.now());
            this.completedDrawBound = drawBound;
            this.completedSequence = sequence;
            this.packetStatus = drawBound === 0 ? 'empty' : 'ready';
        } catch (error) {
            this.packetStatus = 'failed';
            throw error;
        }
    }
}
