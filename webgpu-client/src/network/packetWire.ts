import {
    NEW_BOID_SLOT_MASK,
    PACKED_UPDATE_BOID_BYTES,
    PACKED_NEW_BOID_BYTES,
    onNetworkPacketReceived,
} from './cudaPacket';
import type { PacketCameraData } from './cudaPacket';

export const NETWORK_PACKET_HEADER_BYTES = 92;

export function receiveNetworkMessage(message: ArrayBuffer, slotCapacity: number): void {
    if (!Number.isInteger(slotCapacity) || slotCapacity <= 0 || slotCapacity > NEW_BOID_SLOT_MASK) {
        throw new RangeError('Invalid network boid slot capacity');
    }
    if (message.byteLength < NETWORK_PACKET_HEADER_BYTES) {
        throw new RangeError('Network message is shorter than its header');
    }

    const view = new DataView(message);
    const sequence = view.getUint32(0, true);
    const updateLength = view.getUint32(4, true);
    const newLength = view.getUint32(8, true);

    if (updateLength % PACKED_UPDATE_BOID_BYTES !== 0 ||
        updateLength > slotCapacity * PACKED_UPDATE_BOID_BYTES ||
        newLength % PACKED_NEW_BOID_BYTES !== 0 ||
        newLength > slotCapacity * PACKED_NEW_BOID_BYTES ||
        message.byteLength !== NETWORK_PACKET_HEADER_BYTES + updateLength + newLength) {
        throw new RangeError('Invalid network message payload lengths');
    }

    const inverseProjView = new Float32Array(16);
    for (let i = 0; i < inverseProjView.length; i++) {
        inverseProjView[i] = view.getFloat32(24 + i * 4, true);
    }
    if (!inverseProjView.every(Number.isFinite)) {
        throw new RangeError('Invalid network message inverse projection-view matrix');
    }

    const camera: PacketCameraData = {
        position: [view.getFloat32(12, true), view.getFloat32(16, true), view.getFloat32(20, true)],
        inverseProjView,
        maxDepth: view.getFloat32(88, true),
    };
    const updateBytes = new Uint8Array(message, NETWORK_PACKET_HEADER_BYTES, updateLength);
    const newBytes = new Uint8Array(message, NETWORK_PACKET_HEADER_BYTES + updateLength, newLength);

    onNetworkPacketReceived(
        { sequence, byteLength: updateLength }, updateBytes,
        { sequence, byteLength: newLength, camera }, newBytes,
    );
}
