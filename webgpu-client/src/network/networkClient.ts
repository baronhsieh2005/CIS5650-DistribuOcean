import { setNetworkPacketCallback } from './cudaPacket';
import type { NetworkPacket } from './cudaPacket';
import { receiveNetworkMessage } from './packetWire';
import { createCurrentPositionPacket, createPacketAcknowledgment, createReadyMessage, isSessionControl, parseSessionControl } from './sessionWire';
import type { CameraPose, SessionAssignment } from './sessionWire';

const MAX_PENDING_PACKETS = 4;

type Phase = 'connecting' | 'awaitingAssignment' | 'initializing' | 'ready' | 'streaming' | 'closed';

export interface NetworkClientCallbacks {
    onAssignment: (assignment: SessionAssignment) => Promise<void>;
    onStarted: () => void;
    onPacket: (packet: NetworkPacket) => Promise<void>;
    onClosed: (reason: string) => void;
}

export class NetworkClient {
    private readonly socket: WebSocket;
    private readonly callbacks: NetworkClientCallbacks;
    private phase: Phase = 'connecting';
    private assignment: SessionAssignment | undefined;
    private readonly messages: ArrayBuffer[] = [];
    private processing = false;
    private nextSequence = 0;

    constructor(url: string, callbacks: NetworkClientCallbacks) {
        this.callbacks = callbacks;
        this.socket = new WebSocket(url);
        this.socket.binaryType = 'arraybuffer';
        this.socket.addEventListener('open', () => {
            if (!this.closed) this.phase = 'awaitingAssignment';
        });
        this.socket.addEventListener('message', event => this.receive(event.data));
        this.socket.addEventListener('error', () => this.close('WebSocket connection error'));
        this.socket.addEventListener('close', event => {
            this.close(`WebSocket closed (${event.code})`);
        });
    }

    get closed(): boolean { return this.phase === 'closed'; }

    close(reason = 'Client disconnected'): void {
        if (this.closed) return;
        this.phase = 'closed';
        this.messages.length = 0;
        if (this.socket.readyState < WebSocket.CLOSING) this.socket.close();
        this.callbacks.onClosed(reason);
    }

    sendCameraPose(pose: CameraPose): void {
        if (this.phase !== 'streaming' || this.socket.readyState !== WebSocket.OPEN) return;
        this.socket.send(createCurrentPositionPacket(pose));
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
                    void this.initialize(control);
                } else {
                    if (this.phase !== 'ready') throw new Error('Unexpected START message');
                    this.phase = 'streaming';
                    this.callbacks.onStarted();
                }
                return;
            }
            if (this.phase !== 'streaming') throw new Error('Simulation packet received before START');
            if (this.messages.length + Number(this.processing) >= MAX_PENDING_PACKETS) {
                throw new Error('Client pending packet limit reached');
            }
            this.messages.push(message);
            if (!this.processing) void this.processMessages();
        } catch (error) {
            this.fail(error);
        }
    }

    private async initialize(assignment: SessionAssignment): Promise<void> {
        try {
            await this.callbacks.onAssignment(assignment);
            if (this.closed || this.socket.readyState !== WebSocket.OPEN) return;
            this.phase = 'ready';
            this.socket.send(createReadyMessage());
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
                if (sequence !== this.nextSequence) {
                    throw new Error(`Expected network packet ${this.nextSequence}, received ${sequence}`);
                }
                await this.callbacks.onPacket(packet);
                if (this.closed || this.socket.readyState !== WebSocket.OPEN) return;
                this.socket.send(createPacketAcknowledgment(sequence));
                ++this.nextSequence;
            }
        } catch (error) {
            this.fail(error);
        } finally {
            this.processing = false;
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

    
}
