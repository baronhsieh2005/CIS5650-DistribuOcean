import type { NetworkBoidBuffers } from './networkBoidState';

export const PRESENTATION_BYTES_PER_SLOT = 32 + 32 + 4;

export class NetworkPresentation implements NetworkBoidBuffers {
    readonly previousState: GPUBuffer;
    readonly nextState: GPUBuffer;
    readonly newBoidMap: GPUBuffer;
    private readonly buffers: GPUBuffer[] = [];
    private destroyed = false;

    constructor(device: GPUDevice, private readonly slotCapacity: number, bank: number) {
        const make = (name: string, bytes: number, usage: GPUBufferUsageFlags): GPUBuffer => {
            const buffer = device.createBuffer({ label: `network presentation ${bank} ${name}`,
                size: slotCapacity * bytes, usage });
            this.buffers.push(buffer);
            return buffer;
        };
        try {
            const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
            this.previousState = make('previous', 32, storage);
            this.nextState = make('current', 32, storage | GPUBufferUsage.VERTEX);
            this.newBoidMap = make('new slot map', 4, storage);
        } catch (error) {
            this.destroy();
            throw error;
        }
    }

    copyFrom(encoder: GPUCommandEncoder, source: NetworkBoidBuffers, drawBound: number): void {
        if (this.destroyed) throw new Error('Network presentation has been destroyed');
        if (!Number.isInteger(drawBound) || drawBound < 0 || drawBound > this.slotCapacity) {
            throw new RangeError('Invalid network presentation prefix');
        }
        // O3 bounds every presentation read. A later growth copies the larger prefix anew.
        if (drawBound === 0) return;
        encoder.copyBufferToBuffer(source.previousState, 0, this.previousState, 0, drawBound * 32);
        encoder.copyBufferToBuffer(source.nextState, 0, this.nextState, 0, drawBound * 32);
        encoder.copyBufferToBuffer(source.newBoidMap, 0, this.newBoidMap, 0, drawBound * 4);
    }

    destroy(): void {
        if (this.destroyed) return;
        this.destroyed = true;
        for (const buffer of this.buffers) buffer.destroy();
    }
}
