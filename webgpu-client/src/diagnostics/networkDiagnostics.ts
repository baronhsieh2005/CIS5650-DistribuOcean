import type { NetworkPacket } from '../network/cudaPacket';
import { NETWORK_PACKET_HEADER_BYTES } from '../network/packetWire';
import { checkedGpuWork } from '../renderers/networkDecoder';
import type { NetworkDrawState, NetworkStage } from '../stage/networkStage';
import { NetworkDrawDiagnostics } from './networkDrawDiagnostics';

export type XRVisibility = 'visible' | 'visible-blurred' | 'hidden';

export interface XRFrameStats {
    readonly tracked: boolean;
    readonly viewCount: number;
    readonly drawnViews: number;
    readonly submitted: boolean;
    readonly viewports: readonly { readonly width: number; readonly height: number }[];
    readonly drawState?: NetworkDrawState;
}

export interface ClientReference {
    version: 1;
    cameraIndex: number;
    sequence: number;
    slotCapacity: number;
    wireHex: string;
    projection: number[];
    rows: number[][];
}

export function packetWireHex(packet: NetworkPacket): string {
    const updates = packet.update.bytes;
    const newBoids = packet.newBoids.bytes;
    if (updates.buffer !== newBoids.buffer || updates.byteOffset !== NETWORK_PACKET_HEADER_BYTES ||
        newBoids.byteOffset !== updates.byteOffset + updates.byteLength ||
        newBoids.byteOffset + newBoids.byteLength !== updates.buffer.byteLength) {
        throw new Error('Reference capture requires an original N1 wire message');
    }
    return Array.from(new Uint8Array(updates.buffer), byte => byte.toString(16).padStart(2, '0')).join('');
}

export function makeClientReference(cameraIndex: number, packet: NetworkPacket, slotCapacity: number,
    values: Float32Array, uniforms: Float32Array): ClientReference {
    if (values.length !== slotCapacity * 8 || uniforms.length !== 24 || !uniforms.every(Number.isFinite)) {
        throw new RangeError('Invalid GPU reference readback');
    }
    const rows: number[][] = [];
    for (let slot = 0; slot < slotCapacity; ++slot) {
        const offset = slot * 8;
        const active = values[offset + 3];
        if (active !== 0 && active !== 1) throw new Error(`Invalid active flag at slot ${slot}`);
        if (active === 0) continue;
        const position = Array.from(values.subarray(offset, offset + 3));
        if (!position.every(Number.isFinite)) throw new Error(`Nonfinite position at slot ${slot}`);
        rows.push([slot, ...position]);
    }
    return { version: 1, cameraIndex, sequence: packet.update.header.sequence, slotCapacity,
        wireHex: packetWireHex(packet), projection: Array.from(uniforms.subarray(0, 16)), rows };
}

export async function captureClientReference(device: GPUDevice, stage: NetworkStage, cameraIndex: number,
    packet: NetworkPacket): Promise<ClientReference> {
    return checkedGpuWork(device, async () => {
        const stateBytes = stage.slotCapacity * 32;
        const uniformBytes = 96;
        const readback = device.createBuffer({ label: 'R3 reference readback', size: stateBytes + uniformBytes,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        try {
            const encoder = device.createCommandEncoder({ label: 'R3 reference copy' });
            encoder.copyBufferToBuffer(stage.boids.nextState, 0, readback, 0, stateBytes);
            encoder.copyBufferToBuffer(stage.camera.buffer, 0, readback, stateBytes, uniformBytes);
            device.queue.submit([encoder.finish()]);
            await readback.mapAsync(GPUMapMode.READ);
            const data = readback.getMappedRange();
            const result = makeClientReference(cameraIndex, packet, stage.slotCapacity,
                new Float32Array(data, 0, stateBytes / 4), new Float32Array(data, stateBytes, uniformBytes / 4));
            readback.unmap();
            return result;
        } finally {
            readback.destroy();
        }
    });
}

export function summarizeSamples(values: readonly number[]) {
    if (values.length === 0) return { count: 0, mean: null, p50: null, p95: null, max: null };
    const sorted = [...values].sort((a, b) => a - b);
    return { count: sorted.length, mean: sorted.reduce((a, b) => a + b, 0) / sorted.length,
        p50: sorted[Math.ceil(sorted.length * 0.5) - 1], p95: sorted[Math.ceil(sorted.length * 0.95) - 1],
        max: sorted[sorted.length - 1] };
}

function intervals(times: readonly number[]): number[] {
    return times.slice(1).map((time, index) => time - times[index]);
}

export class NetworkBenchmark {
    private startTime: number | undefined;
    private stopTime: number | undefined;
    private hidden = false;
    private hiddenSince: number | undefined;
    private readonly packetTimes: number[] = [];
    private readonly decodeTimes: number[] = [];
    private readonly frameTimes: number[] = [];
    private readonly completionTimes: number[] = [];
    private bytes = 0;
    private xrCallbacks = 0;
    private xrUntrackedCallbacks = 0;
    private xrBoidFrames = 0;
    private xrDrawnViews = 0;
    private xrLastViewCount = 0;
    private xrLastViewports: Array<{ width: number; height: number }> = [];
    private xrMinTrackedViewCount: number | undefined;
    private xrMaxTrackedViewCount: number | undefined;
    private xrVisibilityState: XRVisibility | undefined;
    private xrNotVisibleSince: number | undefined;
    private xrVisibilityInterrupted = false;
    private readonly xrDraw = new NetworkDrawDiagnostics();

    constructor(private readonly warmupMs = 5000, private readonly durationMs = 30000) {}

    start(time: number, hidden: boolean): void {
        this.startTime = time + this.warmupMs;
        this.hiddenSince = hidden ? time : undefined;
    }

    visibility(hidden: boolean, time: number): void {
        if (hidden) {
            this.hiddenSince ??= time;
        } else if (this.hiddenSince !== undefined) {
            this.hidden ||= this.overlapsWindow(this.hiddenSince, time);
            this.hiddenSince = undefined;
        }
    }

    stop(time: number): void {
        if (this.hiddenSince !== undefined) this.hidden ||= this.overlapsWindow(this.hiddenSince, time);
        if (this.xrNotVisibleSince !== undefined) {
            this.xrVisibilityInterrupted ||= this.overlapsWindow(this.xrNotVisibleSince, time);
        }
        this.stopTime ??= time;
    }

    private overlapsWindow(start: number, end: number): boolean {
        return this.startTime !== undefined && Math.max(start, this.startTime) <
            Math.min(end, this.startTime + this.durationMs, this.stopTime ?? end);
    }

    packet(time: number, decodeStart: number, bytes: number): void {
        if (!this.inWindow(time)) return;
        this.packetTimes.push(time);
        this.decodeTimes.push(time - decodeStart);
        this.bytes += bytes;
    }

    frame(event: 'submit' | 'complete', time: number): void {
        if (!this.inWindow(time)) return;
        (event === 'submit' ? this.frameTimes : this.completionTimes).push(time);
    }

    xrFrame(time: number, stats: XRFrameStats): void {
        if (!this.inWindow(time)) return;
        if (!Number.isInteger(stats.viewCount) || stats.viewCount < 0 ||
            !Number.isInteger(stats.drawnViews) || stats.drawnViews < 0 || stats.drawnViews > stats.viewCount ||
            stats.viewports.length !== stats.viewCount || stats.viewports.some(viewport =>
                !Number.isFinite(viewport.width) || !Number.isFinite(viewport.height) ||
                viewport.width < 0 || viewport.height < 0) ||
            (!stats.tracked && (stats.viewCount !== 0 || stats.drawnViews !== 0 || stats.submitted))) {
            throw new RangeError('Invalid XR frame statistics');
        }
        ++this.xrCallbacks;
        if (!stats.tracked) {
            ++this.xrUntrackedCallbacks;
            return;
        }
        this.xrLastViewCount = stats.viewCount;
        this.xrLastViewports = stats.viewports.map(viewport => ({ ...viewport }));
        this.xrMinTrackedViewCount = Math.min(this.xrMinTrackedViewCount ?? stats.viewCount, stats.viewCount);
        this.xrMaxTrackedViewCount = Math.max(this.xrMaxTrackedViewCount ?? stats.viewCount, stats.viewCount);
        if (stats.submitted) this.xrDraw.observe(stats.drawState, stats.drawnViews, stats.viewCount);
        if (stats.submitted && stats.drawnViews > 0) {
            ++this.xrBoidFrames;
            this.xrDrawnViews += stats.drawnViews;
        }
    }

    xrVisibility(state: XRVisibility, time: number): void {
        if (this.stopTime !== undefined) return;
        if (!Number.isFinite(time) || (state !== 'visible' && state !== 'visible-blurred' && state !== 'hidden')) {
            throw new RangeError('Invalid XR visibility observation');
        }
        this.xrVisibilityState = state;
        if (state !== 'visible') {
            this.xrNotVisibleSince ??= time;
        } else if (this.xrNotVisibleSince !== undefined) {
            this.xrVisibilityInterrupted ||= this.overlapsWindow(this.xrNotVisibleSince, time);
            this.xrNotVisibleSince = undefined;
        }
    }

    private inWindow(time: number): boolean {
        return this.startTime !== undefined && time >= this.startTime &&
            time < this.startTime + this.durationMs && (this.stopTime === undefined || time < this.stopTime);
    }

    report(time: number) {
        const end = Math.min(time, this.stopTime ?? time);
        const elapsedMs = this.startTime === undefined ? 0 : Math.max(0, Math.min(this.durationMs, end - this.startTime));
        const rate = (count: number) => elapsedMs > 0 ? count * 1000 / elapsedMs : null;
        return { warmupMs: this.warmupMs, targetDurationMs: this.durationMs, elapsedMs,
            complete: elapsedMs === this.durationMs, hiddenDuringRun: this.hidden || (this.hiddenSince !== undefined && this.overlapsWindow(this.hiddenSince, end)),
            decodedPackets: this.packetTimes.length, decodedPacketsPerSecond: rate(this.packetTimes.length),
            applicationBytes: this.bytes, applicationBytesPerSecond: rate(this.bytes),
            decodeCallbackMs: summarizeSamples(this.decodeTimes),
            decodeCompletionIntervalMs: summarizeSamples(intervals(this.packetTimes)),
            submittedFrames: this.frameTimes.length, submittedFramesPerSecond: rate(this.frameTimes.length),
            completedFrames: this.completionTimes.length, completedFramesPerSecond: rate(this.completionTimes.length),
            renderSubmissionIntervalMs: summarizeSamples(intervals(this.frameTimes)),
            webxr: { callbacks: this.xrCallbacks, untrackedCallbacks: this.xrUntrackedCallbacks,
                boidFrames: this.xrBoidFrames, boidFramesPerSecond: rate(this.xrBoidFrames), drawnViews: this.xrDrawnViews,
                lastViewCount: this.xrLastViewCount, lastViewports: this.xrLastViewports.map(viewport => ({ ...viewport })),
                draw: this.xrDraw.report(),
                minTrackedViewCount: this.xrMinTrackedViewCount ?? null, maxTrackedViewCount: this.xrMaxTrackedViewCount ?? null,
                visibilityState: this.xrVisibilityState ?? null,
                visibilityInterruptedDuringRun: this.xrVisibilityInterrupted || (this.xrNotVisibleSince !== undefined &&
                    this.overlapsWindow(this.xrNotVisibleSince, end)) } };
    }
}

export function addReportButton(label: string, filename: string, report: () => unknown): HTMLButtonElement {
    const button = document.createElement('button');
    button.textContent = label;
    button.addEventListener('click', () => {
        const url = URL.createObjectURL(new Blob([JSON.stringify(report())], { type: 'application/json' }));
        const anchor = document.createElement('a');
        anchor.href = url;
        anchor.download = filename;
        anchor.click();
        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
    document.querySelector('main')!.append(button);
    return button;
}
