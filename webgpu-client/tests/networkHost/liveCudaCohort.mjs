import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

const port = Number(process.argv[2]);
const packets = Number(process.argv[3] ?? '20');
if (process.argv.length < 3 || process.argv.length > 4 ||
    !Number.isInteger(port) || port <= 0 || port > 65535 ||
    !Number.isSafeInteger(packets) || packets <= 0) {
    throw new RangeError('Usage: node liveCudaCohort.mjs <port> [packet-count]; requires a fresh --network-auto-start 2 host');
}

const { connect, assigned, ready, received, closeClient, waitFor } = await import('./networkHostClient.mjs');
const require = createRequire(import.meta.url);
const { createCurrentPositionPacket } = require(resolve('.host-test/client/sessionWire.js'));
const {
    PACKED_UPDATE_BOID_BYTES, PACKED_NEW_BOID_BYTES,
    NEW_BOID_SLOT_MASK, UPDATE_BOID_FREE_COMPONENT,
} = require(resolve('.host-test/client/cudaPacket.js'));

function samePosition(actual, expected) {
    return actual.every((value, index) => Math.abs(value - expected[index]) < 0.0001);
}

function verifyPacket(client, packet) {
    const { cameraIndex, slotCapacity } = client.assignment;
    if (!client.active) client.active = new Uint8Array(slotCapacity);
    const update = packet.update.bytes;
    const fresh = packet.newBoids.bytes;
    const updateCount = update.length / PACKED_UPDATE_BOID_BYTES;
    const camera = packet.newBoids.header.camera;
    assert.ok(camera.position.every(Number.isFinite));
    assert.ok(camera.inverseProjView.every(Number.isFinite));
    assert.ok(camera.maxDepth > 0);

    const updateView = new DataView(update.buffer, update.byteOffset, update.byteLength);
    for (let slot = 0; slot < updateCount; ++slot) {
        const offset = slot * PACKED_UPDATE_BOID_BYTES;
        const free = updateView.getUint16(offset, true) === UPDATE_BOID_FREE_COMPONENT &&
            updateView.getUint16(offset + 2, true) === UPDATE_BOID_FREE_COMPONENT &&
            updateView.getUint16(offset + 4, true) === UPDATE_BOID_FREE_COMPONENT;
        if (free) {
            client.active[slot] = 0;
        } else {
            assert.equal(client.active[slot], 1, `Camera ${cameraIndex}: delta for inactive slot ${slot}`);
        }
    }
    client.active.fill(0, updateCount);
    const newView = new DataView(fresh.buffer, fresh.byteOffset, fresh.byteLength);
    for (let offset = 0; offset < fresh.length; offset += PACKED_NEW_BOID_BYTES) {
        const slot = newView.getUint16(offset, true) & NEW_BOID_SLOT_MASK;
        assert.ok(slot < updateCount, `Camera ${cameraIndex}: new slot ${slot} exceeds the update prefix`);
        assert.equal(client.active[slot], 0, `Camera ${cameraIndex}: duplicate or still-active new slot ${slot}`);
        client.active[slot] = 1;
    }
    assert.ok(updateCount === 0 || client.active[updateCount - 1] === 1);
    client.recordBytes = (client.recordBytes ?? 0) + update.length + fresh.length;
    client.maxActive = Math.max(client.maxActive ?? 0, client.active.reduce((a, b) => a + b, 0));

    if (client.expectedPosition) {
        const matches = samePosition(camera.position, client.expectedPosition);
        if (client.poseObserved) {
            assert.ok(matches, `Camera ${cameraIndex}: camera position changed after its requested pose was observed`);
        } else if (matches) {
            client.poseObserved = true;
        }
    }
}

function assertLive(client) {
    if (client.failure) throw client.failure;
    assert.ok(!client.closed, `Camera ${client.assignment?.cameraIndex}: connection closed unexpectedly`);
}

async function assertWaiting(clients) {
    await delay(200);
    for (const client of clients) {
        assertLive(client);
        assert.ok(!client.started, 'START arrived before every current participant sent READY');
        assert.equal(client.received, 0, 'A simulation packet arrived before START');
    }
}

function sendPose(client, position) {
    assertLive(client);
    assert.ok(client.started);
    client.expectedPosition = position;
    client.poseObserved = false;
    const [x, y, z] = position;
    client.socket.send(createCurrentPositionPacket({ transform: {
        position: { x, y, z },
        orientation: { x: 0, y: 0, z: 0, w: 1 },
    } }));
}

async function poseObserved(client) {
    await waitFor(() => {
        assertLive(client);
        return client.poseObserved;
    }, `camera ${client.assignment.cameraIndex} pose position in packet metadata`, 120000);
}

const clients = [];
function addClient() {
    const client = connect(port, 0, verifyPacket);
    clients.push(client);
    return client;
}

try {
    const first = addClient();
    const firstAssignment = await assigned(first);
    assert.equal(firstAssignment.expectedClients, 2, 'Start the native host with --network-auto-start 2');
    assert.equal(firstAssignment.cameraIndex, 0, 'Use a fresh host with no other clients');
    const survivor = addClient();
    const survivorAssignment = await assigned(survivor);
    assert.equal(survivorAssignment.expectedClients, 2);
    assert.equal(survivorAssignment.cameraIndex, 1);
    assert.equal(survivorAssignment.slotCapacity, firstAssignment.slotCapacity);

    ready(first);
    await assertWaiting([first, survivor]);
    await closeClient(first);
    const replacement = addClient();
    const replacementAssignment = await assigned(replacement);
    assert.deepEqual(replacementAssignment, firstAssignment);
    ready(survivor);
    await assertWaiting([replacement, survivor]);
    ready(replacement);
    await Promise.all([replacement, survivor].map(client => received(client, packets, 120000)));
    assert.ok([replacement, survivor].some(client => client.maxActive > 0),
        'Both cameras remained empty before pose changes; visibility was not exercised');
    console.log('READY barrier and pre-START camera replacement passed');

    sendPose(replacement, [4, 6, 8]);
    sendPose(survivor, [-5, 7, 9]);
    await Promise.all([replacement, survivor].map(poseObserved));
    await Promise.all([replacement, survivor].map(client => received(client, client.received + packets, 120000)));
    console.log('Distinct camera pose positions reached the correct packet streams');

    await closeClient(replacement);
    if (replacement.failure) throw replacement.failure;
    assertLive(survivor);
    const receivedAtDeparture = survivor.received;
    const late = addClient();
    await waitFor(() => {
        if (late.failure) throw late.failure;
        assert.equal(late.assignment, undefined, 'A post-START departure must not make its camera available for reassignment');
        return late.closed;
    }, 'post-START late client rejection');
    sendPose(survivor, [-7, 3, 11]);
    await poseObserved(survivor);
    await received(survivor, survivor.received + packets, 120000);
    assertLive(survivor);
    assert.equal(survivor.assignment.cameraIndex, 1);
    console.log(`Camera 1 survived camera 0 departure: ${survivor.received - receivedAtDeparture} additional consecutive packets`);
    for (const client of [replacement, survivor]) {
        console.log(`Camera ${client.assignment.cameraIndex}: ${client.received} consecutive packets, ` +
            `${client.maxActive} max active slots, ${client.recordBytes} record bytes`);
    }
    console.log('Live CUDA cohort wire, pose-position routing, and slot-lifecycle checks passed');
} finally {
    await Promise.allSettled(clients.map(closeClient));
}
