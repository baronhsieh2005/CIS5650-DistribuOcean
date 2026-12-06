import type { NetworkClientDiagnosticEvent, NetworkClientDiagnosticState } from '../network/networkClient';
import type { XRDiagnosticEvent } from '../webxr/startup';
import type { XRVisibility } from './networkDiagnostics';
import { NetworkDrawDiagnostics } from './networkDrawDiagnostics';

type Milestone = 'connect-requested' | 'xr-session-requested' | 'gpu-device-requested' |
    'xr-session-acquired' | 'xr-reference-space-acquired' | 'gpu-device-acquired' | 'xr-layer-configured' |
    'canvas-configured' | 'socket-created' | 'socket-open' | 'assignment' |
    'decoder-initialization-started' | 'decoder-initialized' |
    'render-pipeline-construction-started' | 'render-pipeline-construction-completed' |
    'initialization-complete' | 'ready-sent' | 'start-received' | 'xr-animation-requested' |
    'first-xr-callback' | 'first-tracked-pose' | 'first-untracked-pose' | 'first-pose-sent' |
    'first-simulation-received' | 'first-packet-parsed' | 'first-packet-callback-started' |
    'first-decode-started' | 'first-decode-completed' | 'first-packet-callback-completed' | 'first-ack-sent' |
    'first-xr-submission' | 'first-boid-frame-submitted' | 'first-clear-only-submission' |
    'socket-error' | 'socket-close' | 'client-close' | 'session-stopped' | 'first-failure' | 'cleanup-failed';

type TimelineEntry = { event: Milestone; timeMs: number; sequence?: number };
type SequenceProgress = {
    count: number;
    firstSequence: number | null;
    lastSequence: number | null;
    firstTimeMs: number | null;
    lastTimeMs: number | null;
};

function sequenceProgress(): SequenceProgress {
    return { count: 0, firstSequence: null, lastSequence: null, firstTimeMs: null, lastTimeMs: null };
}

// These observations start at Connect, independently of the R3 sampling window.
// Only first milestones and fixed-size counters are retained, never packet bodies.
export class SessionDiagnostics {
    private readonly timeline: TimelineEntry[] = [];
    private readonly milestones = new Set<Milestone>();
    private stoppedAt: number | undefined;
    private stopReason: string | undefined;
    private firstFailure: { source: string; reason: string; timeMs: number } | undefined;
    private cleanupFailure: { reason: string; timeMs: number } | undefined;
    private clientState: NetworkClientDiagnosticState | undefined;
    private clientClose: { reason: string; timeMs: number; state: NetworkClientDiagnosticState } | undefined;
    private socketClose: { code: number; reason: string; wasClean: boolean; timeMs: number;
        state: NetworkClientDiagnosticState } | undefined;
    private socketErrorAt: number | undefined;
    private assignment: { cameraIndex: number; slotCapacity: number; expectedClients: number } | undefined;
    private readonly progress = {
        receivedRaw: sequenceProgress(), parsed: sequenceProgress(), callbackStarted: sequenceProgress(),
        callbackCompleted: sequenceProgress(), decodeStarted: sequenceProgress(),
        decodeCompleted: sequenceProgress(), ackSent: sequenceProgress(),
    };
    private receivedBytes = 0;
    private posesSent = 0;
    private maxPendingPackets = 0;
    private maxSocketBufferedBytes = 0;
    private activeDecode: { sequence: number; timeMs: number } | undefined;
    private decodeTotalMs = 0;
    private decodeMaxMs = 0;
    private readonly xr = { callbacks: 0, trackedCallbacks: 0, untrackedCallbacks: 0,
        submissions: 0, boidFrames: 0, clearOnlySubmissions: 0, drawnViews: 0,
        lastViewCount: 0, visibilityState: null as XRVisibility | null, visibilityChanges: 0 };
    private readonly xrDraw = new NetworkDrawDiagnostics();

    constructor(private readonly startTime: number) {
        this.mark('connect-requested', startTime);
    }

    mark(event: Milestone, time: number, sequence?: number): void {
        if (this.milestones.has(event)) return;
        this.milestones.add(event);
        this.timeline.push({ event, timeMs: this.elapsed(time), ...(sequence === undefined ? {} : { sequence }) });
    }

    private elapsed(time: number): number { return Math.max(0, time - this.startTime); }

    private record(progress: SequenceProgress, sequence: number, time: number): void {
        ++progress.count;
        progress.firstSequence ??= sequence;
        progress.lastSequence = sequence;
        progress.firstTimeMs ??= this.elapsed(time);
        progress.lastTimeMs = this.elapsed(time);
    }

    network(event: NetworkClientDiagnosticEvent): void {
        // Browser close details can arrive after the application has already stopped.
        const terminal = event.type === 'socket-close' || event.type === 'socket-error' || event.type === 'client-close';
        if (this.stoppedAt !== undefined && !terminal) return;
        this.clientState = { ...event.state };
        this.maxPendingPackets = Math.max(this.maxPendingPackets,
            event.state.queuedPackets + Number(event.state.processingPacket));
        this.maxSocketBufferedBytes = Math.max(this.maxSocketBufferedBytes, event.state.socketBufferedBytes ?? 0);
        switch (event.type) {
        case 'socket-open':
        case 'initialization-complete':
        case 'ready-sent':
        case 'start-received':
            this.mark(event.type, event.time);
            break;
        case 'assignment':
            this.assignment = { cameraIndex: event.cameraIndex, slotCapacity: event.slotCapacity,
                expectedClients: event.expectedClients };
            this.mark('assignment', event.time);
            break;
        case 'simulation-received':
            this.receivedBytes += event.byteLength;
            this.record(this.progress.receivedRaw, event.rawSequence, event.time);
            this.mark('first-simulation-received', event.time, event.rawSequence);
            break;
        case 'packet-parsed':
            this.record(this.progress.parsed, event.sequence, event.time);
            this.mark('first-packet-parsed', event.time, event.sequence);
            break;
        case 'packet-callback-started':
            this.record(this.progress.callbackStarted, event.sequence, event.time);
            this.mark('first-packet-callback-started', event.time, event.sequence);
            break;
        case 'packet-callback-completed':
            this.record(this.progress.callbackCompleted, event.sequence, event.time);
            this.mark('first-packet-callback-completed', event.time, event.sequence);
            break;
        case 'ack-sent':
            this.record(this.progress.ackSent, event.sequence, event.time);
            this.mark('first-ack-sent', event.time, event.sequence);
            break;
        case 'pose-sent':
            ++this.posesSent;
            this.mark('first-pose-sent', event.time);
            break;
        case 'socket-error':
            this.socketErrorAt ??= this.elapsed(event.time);
            this.mark('socket-error', event.time);
            break;
        case 'socket-close':
            this.socketClose ??= { code: event.code, reason: event.reason, wasClean: event.wasClean,
                timeMs: this.elapsed(event.time), state: { ...event.state } };
            this.mark('socket-close', event.time);
            break;
        case 'client-close':
            this.clientClose ??= { reason: event.reason, timeMs: this.elapsed(event.time), state: { ...event.state } };
            this.mark('client-close', event.time);
            break;
        }
    }

    xrEvent(event: XRDiagnosticEvent): void {
        if (this.stoppedAt !== undefined) return;
        switch (event.type) {
        case 'session-acquired': this.mark('xr-session-acquired', event.time); break;
        case 'reference-space-acquired': this.mark('xr-reference-space-acquired', event.time); break;
        case 'layer-configured': this.mark('xr-layer-configured', event.time); break;
        case 'animation-requested': this.mark('xr-animation-requested', event.time); break;
        case 'callback-entered':
            ++this.xr.callbacks;
            this.mark('first-xr-callback', event.time);
            break;
        case 'tracked-pose':
            ++this.xr.trackedCallbacks;
            this.mark('first-tracked-pose', event.time);
            break;
        case 'untracked-pose':
            ++this.xr.untrackedCallbacks;
            this.mark('first-untracked-pose', event.time);
            break;
        case 'frame-submitted':
            this.xrDraw.observe(event.drawState, event.drawnViews, event.viewCount);
            ++this.xr.submissions;
            this.xr.lastViewCount = event.viewCount;
            this.xr.drawnViews += event.drawnViews;
            this.mark('first-xr-submission', event.time);
            if (event.drawnViews > 0) {
                ++this.xr.boidFrames;
                this.mark('first-boid-frame-submitted', event.time);
            } else {
                ++this.xr.clearOnlySubmissions;
                this.mark('first-clear-only-submission', event.time);
            }
            break;
        }
    }

    xrVisibility(state: XRVisibility): void {
        if (this.stoppedAt !== undefined) return;
        if (this.xr.visibilityState !== null && state !== this.xr.visibilityState) ++this.xr.visibilityChanges;
        this.xr.visibilityState = state;
    }

    decodeStarted(sequence: number, time: number): void {
        if (this.stoppedAt !== undefined) return;
        this.activeDecode = { sequence, timeMs: this.elapsed(time) };
        this.record(this.progress.decodeStarted, sequence, time);
        this.mark('first-decode-started', time, sequence);
    }

    decodeCompleted(sequence: number, time: number): void {
        if (this.stoppedAt !== undefined) return;
        if (this.activeDecode?.sequence === sequence) {
            const duration = Math.max(0, this.elapsed(time) - this.activeDecode.timeMs);
            this.decodeTotalMs += duration;
            this.decodeMaxMs = Math.max(this.decodeMaxMs, duration);
            this.activeDecode = undefined;
        }
        this.record(this.progress.decodeCompleted, sequence, time);
        this.mark('first-decode-completed', time, sequence);
    }

    failure(source: string, reason: string, time: number): void {
        if (this.stoppedAt !== undefined || this.firstFailure) return;
        this.firstFailure = { source, reason, timeMs: this.elapsed(time) };
        this.mark('first-failure', time);
    }

    cleanupFailed(reason: string, time: number): void {
        this.cleanupFailure ??= { reason, timeMs: this.elapsed(time) };
        this.mark('cleanup-failed', time);
    }

    stop(reason: string, time: number): void {
        if (this.stoppedAt !== undefined) return;
        this.stoppedAt = time;
        this.stopReason = reason;
        this.mark('session-stopped', time);
    }

    report(time: number) {
        return { version: 1, variant: 's1-session-v1', clock: 'performance.now',
            timeOrigin: 'validated Connect request', scope: 'lifetime until first application stop; later transport close retained',
            elapsedMs: this.elapsed(this.stoppedAt ?? time), exportedAtMs: this.elapsed(time),
            stop: this.stoppedAt === undefined ? null : { reason: this.stopReason!, timeMs: this.elapsed(this.stoppedAt) },
            firstFailure: this.firstFailure ? { ...this.firstFailure } : null,
            cleanupFailure: this.cleanupFailure ? { ...this.cleanupFailure } : null,
            assignment: this.assignment ? { ...this.assignment } : null,
            timeline: this.timeline.map(entry => ({ ...entry })),
            transport: { clientClose: this.clientClose ? { ...this.clientClose, state: { ...this.clientClose.state } } : null,
                socketClose: this.socketClose ? { ...this.socketClose, state: { ...this.socketClose.state } } : null,
                socketErrorAtMs: this.socketErrorAt ?? null,
                latestState: this.clientState ? { ...this.clientState } : null,
                maxPendingPackets: this.maxPendingPackets, maxSocketBufferedBytes: this.maxSocketBufferedBytes },
            packets: { receivedRaw: { ...this.progress.receivedRaw }, receivedApplicationBytes: this.receivedBytes,
                parsed: { ...this.progress.parsed }, callbackStarted: { ...this.progress.callbackStarted },
                callbackCompleted: { ...this.progress.callbackCompleted }, decodeStarted: { ...this.progress.decodeStarted },
                decodeCompleted: { ...this.progress.decodeCompleted }, ackSent: { ...this.progress.ackSent },
                posesSent: this.posesSent,
                decodeInFlight: this.activeDecode ? { ...this.activeDecode } : null,
                decodeCallbackMs: { count: this.progress.decodeCompleted.count,
                    mean: this.progress.decodeCompleted.count > 0 ? this.decodeTotalMs / this.progress.decodeCompleted.count : null,
                    max: this.progress.decodeCompleted.count > 0 ? this.decodeMaxMs : null } },
            webxr: { ...this.xr, draw: this.xrDraw.report() } };
    }
}
