import { NEW_BOID_SLOT_MASK } from './cudaPacket';
import { NETWORK_PACKET_HEADER_BYTES } from './packetWire';

const CONTROL_PREFIX = [0x44, 0x4f, 1] as const;
const ASSIGNMENT = 1;
const READY = 2;
const START = 3;
const ACK = 4;
const CAMERA_POSE = 5;

export interface CameraPose {
    readonly transform: {
        readonly position: { readonly x: number; readonly y: number; readonly z: number };
        readonly orientation: { readonly x: number; readonly y: number; readonly z: number; readonly w: number };
    };
}

export interface SessionAssignment {
    type: 'assignment';
    cameraIndex: number;
    slotCapacity: number;
    expectedClients: number;
}

export type SessionControl = SessionAssignment | { type: 'start' };

export function isSessionControl(message: ArrayBuffer): boolean {
    return message.byteLength < NETWORK_PACKET_HEADER_BYTES;
}

export function parseSessionControl(message: ArrayBuffer): SessionControl {
    const bytes = new Uint8Array(message);
    if (bytes.length < 4 || !CONTROL_PREFIX.every((value, i) => bytes[i] === value)) {
        throw new RangeError('Invalid session control header');
    }
    if (bytes[3] === START && bytes.length === 4) {
        return { type: 'start' };
    }
    if (bytes[3] === ASSIGNMENT && bytes.length === 16) {
        const view = new DataView(message);
        const cameraIndex = view.getUint32(4, true);
        const slotCapacity = view.getUint32(8, true);
        const expectedClients = view.getUint32(12, true);
        if (expectedClients === 0 || cameraIndex >= expectedClients ||
            slotCapacity === 0 || slotCapacity > NEW_BOID_SLOT_MASK) {
            throw new RangeError('Invalid session assignment');
        }
        return { type: 'assignment', cameraIndex, slotCapacity, expectedClients };
    }
    throw new RangeError('Invalid session control type or length');
}

export function createReadyMessage(): Uint8Array {
    return new Uint8Array([...CONTROL_PREFIX, READY]);
}

export function createPacketAcknowledgment(sequence: number): Uint8Array {
    if (!Number.isInteger(sequence) || sequence < 0 || sequence > 0xffffffff) {
        throw new RangeError('Invalid acknowledged packet sequence');
    }
    const message = new Uint8Array(8);
    message.set([...CONTROL_PREFIX, ACK]);
    new DataView(message.buffer).setUint32(4, sequence, true);
    return message;
}

export function createCurrentPositionPacket(pose: CameraPose): Uint8Array {
    const { position, orientation } = pose.transform;
    const values = [position.x, position.y, position.z,
        orientation.x, orientation.y, orientation.z, orientation.w];
    if (!values.every(value => Number.isFinite(value) && Number.isFinite(Math.fround(value)))) {
        throw new RangeError('Camera pose components must be finite float32 values');
    }
    const message = new Uint8Array(32);
    message.set([...CONTROL_PREFIX, CAMERA_POSE]);
    const view = new DataView(message.buffer);
    values.forEach((value, index) => view.setFloat32(4 + index * 4, value, true));
    return message;
}
