import { setNetworkPacketCallback } from './cudaPacket';
import type { NetworkPacket } from './cudaPacket';
import { receiveNetworkMessage } from './packetWire';
import { createCurrentPositionPacket, createPacketAcknowledgment, createReadyMessage, isSessionControl, parseSessionControl } from './sessionWire';
import type { CameraPose, SessionAssignment } from './sessionWire';

const MAX_PENDING_PACKETS = 8;

type Phase = 'connecting' | 'awaitingAssignment' | 'initializing' | 'ready' | 'streaming' | 'closed';

export interface NetworkClientDiagnosticState {
    phase: Phase;
    queuedPackets: number;
    processingPacket: boolean;
    processingSequence: number | null;
    nextExpectedSequence: number;
    socketReadyState: number;
    socketBufferedBytes: number | null;
}

type NetworkClientDiagnosticData =
    | { type: 'socket-open' | 'socket-error' | 'initialization-complete' | 'ready-sent' | 'start-received' | 'pose-sent' | 'packet-queued' }
    | { type: 'socket-close'; code: number; reason: string; wasClean: boolean }
    | { type: 'assignment'; cameraIndex: number; slotCapacity: number; expectedClients: number }
    | { type: 'simulation-received'; byteLength: number; rawSequence: number }
    | { type: 'packet-parsed' | 'packet-callback-started' | 'packet-callback-completed' | 'ack-sent'; sequence: number }
    | { type: 'client-close'; reason: string };

export type NetworkClientDiagnosticEvent = NetworkClientDiagnosticData & {
    time: number;
    state: NetworkClientDiagnosticState;
};

export interface NetworkClientCallbacks {
    onAssignment: (assignment: SessionAssignment) => Promise<void>;
    onStarted: () => void;
    onPacket: (packet: NetworkPacket) => Promise<void>;
    onClosed: (reason: string) => void;
    onDiagnostic?: (event: NetworkClientDiagnosticEvent) => void;
}

export class NetworkClient {
    private readonly socket: WebSocket;
    private readonly callbacks: NetworkClientCallbacks;
    private phase: Phase = 'connecting';
    private assignment: SessionAssignment | undefined;
    private readonly messages: ArrayBuffer[] = [];
    private processing = false;
    private processingSequence: number | null = null;
    private nextSequence = 0;

    constructor(url: string, callbacks: NetworkClientCallbacks) {
        this.callbacks = callbacks;
        this.socket = new WebSocket(url);
        this.socket.binaryType = 'arraybuffer';
        this.socket.addEventListener('open', () => {
            if (!this.closed) this.phase = 'awaitingAssignment';
            this.observe({ type: 'socket-open' });
        });
        this.socket.addEventListener('message', event => this.receive(event.data));
        this.socket.addEventListener('error', () => {
            this.observe({ type: 'socket-error' });
            this.close('WebSocket connection error');
        });
        this.socket.addEventListener('close', event => {
            this.observe({ type: 'socket-close', code: event.code, reason: event.reason, wasClean: event.wasClean });
            this.close(`WebSocket closed (${event.code})`);
        });
    }

    get closed(): boolean { return this.phase === 'closed'; }

    close(reason = 'Client disconnected'): void {
        if (this.closed) return;
        this.observe({ type: 'client-close', reason });
        this.phase = 'closed';
        this.messages.length = 0;
        if (this.socket.readyState < WebSocket.CLOSING) this.socket.close();
        this.callbacks.onClosed(reason);
    }

    sendCameraPose(pose: CameraPose): void {
        if (this.phase !== 'streaming' || this.socket.readyState !== WebSocket.OPEN) return;
        this.socket.send(createCurrentPositionPacket(pose));
        this.observe({ type: 'pose-sent' });
    }

    private receive(message: unknown): void {
        if (this.closed) return;
        try {
            if (!(message instanceof ArrayBuffer)) {
                throw new Error('Expected a binary WebSocket message');
            }
            if (isSessionControl(message)) {
                const control = parseSessionControl(message);
                if (control.type === 'assignment') {
                    if (this.phase !== 'awaitingAssignment') throw new Error('Unexpected camera assignment');
                    this.assignment = control;
                    this.phase = 'initializing';
                    this.observe({ type: 'assignment', cameraIndex: control.cameraIndex,
                        slotCapacity: control.slotCapacity, expectedClients: control.expectedClients });
                    void this.initialize(control);
                } else {
                    if (this.phase !== 'ready') throw new Error('Unexpected START message');
                    this.phase = 'streaming';
                    this.observe({ type: 'start-received' });
                    this.callbacks.onStarted();
                }
                return;
            }
            if (this.callbacks.onDiagnostic) {
                // This is an unvalidated header value, before parsing or sequence checks.
                this.observe({ type: 'simulation-received', byteLength: message.byteLength,
                    rawSequence: new DataView(message).getUint32(0, true) });
            }
            if (this.phase !== 'streaming') throw new Error('Simulation packet received before START');
            if (this.messages.length + Number(this.processing) >= MAX_PENDING_PACKETS) {
                throw new Error('Client pending packet limit reached');
            }
            this.messages.push(message);
            this.observe({ type: 'packet-queued' });
            if (!this.processing) void this.processMessages();
        } catch (error) {
            this.fail(error);
        }
    }

    private async initialize(assignment: SessionAssignment): Promise<void> {
        try {
            await this.callbacks.onAssignment(assignment);
            this.observe({ type: 'initialization-complete' });
            if (this.closed || this.socket.readyState !== WebSocket.OPEN) return;
            this.phase = 'ready';
            this.socket.send(createReadyMessage());
            this.observe({ type: 'ready-sent' });
        } catch (error) {
            this.fail(error);
        }
    }

    private async processMessages(): Promise<void> {
        this.processing = true;
        try {
            while (!this.closed && this.messages.length > 0) {
                const message = this.messages.shift()!;
                const packet = this.parsePacket(message);
                const sequence = packet.update.header.sequence;
                this.processingSequence = sequence;
                this.observe({ type: 'packet-parsed', sequence });
                if (sequence !== this.nextSequence) {
                    throw new Error(`Expected network packet ${this.nextSequence}, received ${sequence}`);
                }
                this.observe({ type: 'packet-callback-started', sequence });
                await this.callbacks.onPacket(packet);
                this.observe({ type: 'packet-callback-completed', sequence });
                if (this.closed || this.socket.readyState !== WebSocket.OPEN) return;
                this.socket.send(createPacketAcknowledgment(sequence));
                ++this.nextSequence;
                this.observe({ type: 'ack-sent', sequence });
                this.processingSequence = null;
            }
        } catch (error) {
            this.fail(error);
        } finally {
            this.processing = false;
            this.processingSequence = null;
        }
    }

    private parsePacket(message: ArrayBuffer): NetworkPacket {
        let packet: NetworkPacket | undefined;
        setNetworkPacketCallback(value => { packet = value; });
        receiveNetworkMessage(message, this.assignment!.slotCapacity);
        if (!packet) throw new Error('Network packet callback did not receive a packet');
        const result = packet;
        packet = undefined;
        return result;
    }

    private fail(error: unknown): void {
        this.close(error instanceof Error ? error.message : String(error));
    }

    private observe(event: NetworkClientDiagnosticData): void {
        if (!this.callbacks.onDiagnostic) return;
        try {
            this.callbacks.onDiagnostic({ ...event, time: performance.now(), state: {
                phase: this.phase,
                queuedPackets: this.messages.length,
                processingPacket: this.processing,
                processingSequence: this.processingSequence,
                nextExpectedSequence: this.nextSequence,
                socketReadyState: this.socket.readyState,
                socketBufferedBytes: Number.isFinite(this.socket.bufferedAmount) ? this.socket.bufferedAmount : null,
            } });
        } catch {
            // Observation must not change transport or acknowledgment behavior.
        }
    }
}
