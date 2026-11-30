import assert from 'node:assert/strict';
import { setTimeout as delay } from 'node:timers/promises';
import { connect, assigned, ready, received, closeClient } from './networkHostClient.mjs';

const port = Number(process.argv[2]);
const count = Number(process.argv[3]);
const packets = Number(process.argv[4] ?? '20');
if (!Number.isInteger(port) || port <= 0 || port > 65535 ||
    !Number.isInteger(count) || count <= 0 ||
    !Number.isInteger(packets) || packets <= 0) {
    throw new RangeError('Usage: node liveCudaSmoke.mjs <port> <expected-clients> [packet-count]');
}

function verifyPacket(client, packet) {
    const { slotCapacity } = client.assignment;
    if (!client.active) client.active = new Uint8Array(slotCapacity);
    const update = packet.update.bytes;
    const fresh = packet.newBoids.bytes;
    const updateCount = update.length / 6;
    const camera = packet.newBoids.header.camera;
    assert.ok(camera.position.every(Number.isFinite));
    assert.ok(camera.inverseProjView.every(Number.isFinite));
    assert.ok(camera.maxDepth > 0);
    const updateView = new DataView(update.buffer, update.byteOffset, update.byteLength);
    for (let slot = 0; slot < updateCount; ++slot) {
        const offset = slot * 6;
        const free = updateView.getUint16(offset, true) === 0xffff &&
            updateView.getUint16(offset + 2, true) === 0xffff &&
            updateView.getUint16(offset + 4, true) === 0xffff;
        if (free) {
            client.active[slot] = 0;
        } else {
            assert.equal(client.active[slot], 1, `Delta for inactive slot ${slot}`);
        }
    }
    client.active.fill(0, updateCount);
    const newView = new DataView(fresh.buffer, fresh.byteOffset, fresh.byteLength);
    for (let offset = 0; offset < fresh.length; offset += 6) {
        const slot = newView.getUint16(offset, true) & 0x7fff;
        assert.ok(slot < updateCount, `New slot ${slot} lies outside the current update high-water mark`);
        assert.equal(client.active[slot], 0, `Duplicate or still-active new slot ${slot}`);
        client.active[slot] = 1;
    }
    assert.ok(updateCount === 0 || client.active[updateCount - 1] === 1);
    client.recordBytes = (client.recordBytes ?? 0) + update.length + fresh.length;
    client.maxActive = Math.max(client.maxActive ?? 0, client.active.reduce((a, b) => a + b, 0));
}

const clients = Array.from({ length: count }, () => connect(port, 0, verifyPacket));
try {
    const assignments = await Promise.all(clients.map(assigned));
    assert.deepEqual(assignments.map(a => a.cameraIndex).sort((a, b) => a - b), Array.from({ length: count }, (_, i) => i));
    assert.ok(assignments.every(a => a.expectedClients === count));
    for (const client of clients.slice(0, -1)) ready(client);
    await delay(200);
    for (const client of clients) {
        assert.ok(!client.started && !client.closed && !client.failure);
        assert.equal(client.received, 0);
    }
    ready(clients.at(-1));
    await Promise.all(clients.map(client => received(client, packets, 120000)));
    for (const client of clients) {
        console.log(`Camera ${client.assignment.cameraIndex}: ${client.received} consecutive packets, ` +
            `${client.maxActive} max active slots, ${client.recordBytes} record bytes`);
    }
    assert.ok(clients.some(client => client.maxActive > 0), 'All cameras remained empty; visibility was not exercised');
    console.log('Wire and slot-lifecycle smoke test passed');
} finally {
    await Promise.allSettled(clients.map(closeClient));
}
