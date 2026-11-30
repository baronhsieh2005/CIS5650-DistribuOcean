import type { NetworkPacket } from '../network/cudaPacket';
import type { NetworkBoidState } from '../renderers/networkBoidState';
import { checkedGpuWork, createNetworkDecoder, decodeNetworkPacket } from '../renderers/networkDecoder';
import { NetworkCamera } from './networkCamera';

export class NetworkStage {
    private packetReady = false;

    get renderable(): boolean { return this.packetReady; }

    private constructor(private readonly device: GPUDevice, readonly camera: NetworkCamera,
        readonly boids: NetworkBoidState, readonly slotCapacity: number) {}

    static async create(device: GPUDevice, slotCapacity: number, shaderSource: string): Promise<NetworkStage> {
        const boids = await createNetworkDecoder(device, slotCapacity, shaderSource);
        const camera = await checkedGpuWork(device, async () => new NetworkCamera(device));
        return new NetworkStage(device, camera, boids, slotCapacity);
    }

    async decode(packet: NetworkPacket): Promise<void> {
        this.packetReady = false;
        await decodeNetworkPacket(this.device, this.boids, packet, () => {
            this.camera.update(packet.newBoids.header.camera);
        });
        this.packetReady = true;
    }
}
