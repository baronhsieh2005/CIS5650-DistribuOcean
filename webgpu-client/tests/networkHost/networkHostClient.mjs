import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

const require = createRequire(import.meta.url);
const { isSessionControl, parseSessionControl, createReadyMessage, createPacketAcknowledgment } = require(resolve('.host-test/client/sessionWire.js'));
const { receiveNetworkMessage } = require(resolve('.host-test/client/packetWire.js'));
const { setNetworkPacketCallback } = require(resolve('.host-test/client/cudaPacket.js'));

export async function waitFor(condition, description, timeout = 10000) {
    const deadline = Date.now() + timeout;
    while (Date.now() < deadline) {
        const result = condition();
        if (result) return result;
        await delay(10);
    }
    throw new Error(`Timed out waiting for ${description}`);
}

export function connect(port, keepPackets = 12, verifyPacket, acknowledge = true) {
    const socket = new WebSocket(`ws://127.0.0.1:${port}`);
    socket.binaryType = 'arraybuffer';
    const client = { socket, assignment: undefined, ready: false, started: false, packets: [], received: 0, closed: false };
    socket.addEventListener('message', event => {
        try {
            assert.ok(event.data instanceof ArrayBuffer);
            if (isSessionControl(event.data)) {
                const control = parseSessionControl(event.data);
                if (control.type === 'assignment') {
                    assert.ok(!client.assignment && !client.started);
                    client.assignment = control;
                } else {
                    assert.ok(client.assignment && client.ready && !client.started);
                    client.started = true;
                }
                return;
            }
            assert.ok(client.assignment && client.started);
            let packet;
            setNetworkPacketCallback(value => { packet = value; });
            receiveNetworkMessage(event.data, client.assignment.slotCapacity);
            assert.ok(packet);
            assert.equal(packet.update.header.sequence, client.received);
            if (verifyPacket) verifyPacket(client, packet);
            if (acknowledge) socket.send(createPacketAcknowledgment(packet.update.header.sequence));
            ++client.received;
            if (client.packets.length < keepPackets) client.packets.push(packet);
        } catch (error) {
            client.failure = error;
            socket.close();
        }
    });
    socket.addEventListener('close', () => { client.closed = true; });
    socket.addEventListener('error', () => {});
    return client;
}

export async function assigned(client) {
    return waitFor(() => {
        if (client.failure) throw client.failure;
        if (client.closed) throw new Error('Client closed before assignment');
        return client.assignment;
    }, 'assignment');
}

export function ready(client) {
    assert.ok(client.assignment && !client.started && !client.ready);
    client.ready = true;
    client.socket.send(createReadyMessage());
}

export async function received(client, count, timeout = 10000) {
    return waitFor(() => {
        if (client.failure) throw client.failure;
        if (client.closed) throw new Error('Client closed before expected packets');
        return client.received >= count;
    }, `${count} simulation packets`, timeout);
}

export async function closeClient(client) {
    client.socket.close();
    await waitFor(() => client.closed, 'client close');
}
