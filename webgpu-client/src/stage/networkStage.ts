import type { NetworkPacket } from '../network/cudaPacket';
import type { NetworkBoidState } from '../renderers/networkBoidState';
import { checkedGpuWork, createNetworkDecoder, decodeNetworkPacket } from '../renderers/networkDecoder';
import { NetworkPresentation, PRESENTATION_BYTES_PER_SLOT } from '../renderers/networkPresentation';
import { NetworkCamera } from './networkCamera';
import { NetworkInterpolation } from './networkInterpolation';
import type { NetworkInterpolationTiming } from './networkInterpolation';

export type NetworkDrawStatus = 'unpublished' | 'decoding' | 'empty' | 'ready' | 'failed' | 'disposed';

export interface NetworkDrawState {
    readonly status: NetworkDrawStatus;
    readonly drawBound: number;
    readonly slotCapacity: number;
    readonly completedSequence: number | null;
    readonly decodingSequence?: number | null;
    readonly presentationBank?: number | null;
}

interface PresentationBank {
    readonly boids: NetworkPresentation;
    readonly camera: NetworkCamera;
    readonly interpolationBindGroup: GPUBindGroup;
}

export interface NetworkPresentationGeneration extends PresentationBank {
    readonly bank: number;
    readonly sequence: number;
    readonly drawBound: number;
    readonly timing: NetworkInterpolationTiming;
}

export class NetworkStage {
    private packetStatus: NetworkDrawStatus = 'unpublished';
    private published: NetworkPresentationGeneration | undefined;
    private decodingSequence: number | undefined;
    private completedCopies = 0;
    private completedCopyBytes = 0;
    private cancelDecode: (() => void) | undefined;

    private get disposed(): boolean { return this.packetStatus === 'disposed'; }
    get renderable(): boolean { return this.packetStatus === 'ready' || this.packetStatus === 'empty'; }
    get presentation(): NetworkPresentationGeneration | undefined { return this.renderable ? this.published : undefined; }
    get camera(): NetworkCamera { return this.published?.camera ?? this.banks[0].camera; }
    get drawCount(): number { return this.published?.drawBound ?? 0; }
    get drawState(): NetworkDrawState {
        return { status: this.packetStatus, drawBound: this.drawCount, slotCapacity: this.slotCapacity,
            completedSequence: this.published?.sequence ?? null, decodingSequence: this.decodingSequence ?? null,
            presentationBank: this.published?.bank ?? null };
    }

    private constructor(private readonly device: GPUDevice, readonly boids: NetworkBoidState,
        readonly slotCapacity: number, readonly interpolation: NetworkInterpolation,
        private readonly banks: readonly PresentationBank[]) {
        // Queue completion and error scopes alone do not establish that the device is still alive.
        void device.lost.then(() => this.dispose());
    }

    static async create(device: GPUDevice, slotCapacity: number, shaderSource: string,
        interpolate = true, swimming = false): Promise<NetworkStage> {
        const boids = await createNetworkDecoder(device, slotCapacity, shaderSource);
        const snapshots: NetworkPresentation[] = [];
        const cameras: NetworkCamera[] = [];
        let interpolation: NetworkInterpolation | undefined;
        let stage: NetworkStage | undefined;
        try {
            return await checkedGpuWork(device, async () => {
                for (let bank = 0; bank < 2; ++bank) {
                    snapshots.push(new NetworkPresentation(device, slotCapacity, bank));
                    cameras.push(new NetworkCamera(device));
                }
                interpolation = new NetworkInterpolation(device, snapshots[0], interpolate, swimming);
                const banks = snapshots.map((snapshot, index) => ({ boids: snapshot, camera: cameras[index],
                    interpolationBindGroup: index === 0 ? interpolation!.bindGroup : interpolation!.createBindGroup(snapshot) }));
                stage = new NetworkStage(device, boids, slotCapacity, interpolation, banks);
                return stage;
            });
        } catch (error) {
            if (stage) stage.dispose();
            else {
                interpolation?.destroy();
                for (const camera of cameras) camera.destroy();
                for (const snapshot of snapshots) snapshot.destroy();
                boids.destroy();
            }
            throw error;
        }
    }

    presentationReport() {
        return { version: 1, variant: 'o2-banked-presentation-v1', scope: 'session lifetime until disposal',
            bankCount: 2, copyScope: 'validated slot prefix', allocatedSnapshotBytes: 2 * this.slotCapacity * PRESENTATION_BYTES_PER_SLOT,
            completedCopies: this.completedCopies, completedCopyBytes: this.completedCopyBytes,
            completedSequence: this.published?.sequence ?? null, completedBound: this.published?.drawBound ?? null,
            decodingSequence: this.decodingSequence ?? null, status: this.packetStatus };
    }

    dispose(): void {
        if (this.disposed) return;
        // All existing consumers encode and submit synchronously on this same queue.
        // Destruction is safe for submitted work; no later decode may publish or submit.
        this.packetStatus = 'disposed';
        this.cancelDecode?.();
        for (const bank of this.banks) {
            bank.boids.destroy();
            bank.camera.destroy();
        }
        this.interpolation.destroy();
        this.boids.destroy();
    }

    async decode(packet: NetworkPacket): Promise<void> {
        if (this.disposed) throw new Error('Network stage has been disposed');
        if (this.packetStatus === 'failed') throw new Error('Network stage requires a fresh session');
        if (this.decodingSequence !== undefined) throw new Error('A network packet is already decoding');
        const sequence = packet.update.header.sequence;
        this.decodingSequence = sequence;
        const index = this.published ? 1 - this.published.bank : 0;
        const bank = this.banks[index];
        try {
            const cancelled = new Promise<void>(resolve => { this.cancelDecode = resolve; });
            const pending = decodeNetworkPacket(this.device, this.boids, packet,
                () => bank.camera.update(packet.newBoids.header.camera),
                (encoder, drawBound) => bank.boids.copyFrom(encoder, this.boids, drawBound));
            const drawBound = await Promise.race([pending, cancelled]);
            if (this.disposed || drawBound === undefined) {
                throw new Error('Network stage decode cancelled');
            }
            this.interpolation.complete(performance.now());
            const timing = Object.freeze(this.interpolation.timing);
            this.published = Object.freeze({ ...bank, bank: index, sequence, drawBound, timing });
            ++this.completedCopies;
            this.completedCopyBytes += drawBound * PRESENTATION_BYTES_PER_SLOT;
            this.packetStatus = drawBound === 0 ? 'empty' : 'ready';
        } catch (error) {
            if (!this.disposed) this.packetStatus = 'failed';
            throw error;
        } finally {
            this.cancelDecode = undefined;
            this.decodingSequence = undefined;
        }
    }
}
