import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { test } from 'node:test';
import { connect, assigned, ready, received, closeClient, waitFor } from './networkHostClient.mjs';

const executable = resolve(process.env.NETWORK_HOST_TEST_SERVER ?? (process.platform === 'win32'
    ? '.host-test/build/Release/networkHostTestServer.exe' : '.host-test/build/networkHostTestServer'));
const unacknowledgedPacketLimit = 8;

async function startServer(t, count, mode = 'normal') {
    const child = spawn(executable, ['0', String(count), mode], { windowsHide: true });
    let output = '';
    let errors = '';
    let spawnError;
    child.stdout.on('data', data => { output += data.toString(); });
    child.stderr.on('data', data => { errors += data.toString(); });
    child.on('error', error => { spawnError = error; });
    const exited = new Promise(resolveExit => child.once('close', (code, signal) => resolveExit({ code, signal })));
    t.after(async () => {
        if (!spawnError && child.exitCode === null && child.signalCode === null) child.kill('SIGTERM');
        await exited;
    });
    const match = await waitFor(() => {
        if (spawnError) throw spawnError;
        if (child.exitCode !== null || child.signalCode !== null) throw new Error(`Server stopped: ${output}\n${errors}`);
        return output.match(/Listening on 127\.0\.0\.1:(\d+)\r?\n/);
    }, 'server startup');
    return { port: Number(match[1]), child, exited, output: () => output, errors: () => errors };
}

function verifyNormalPacket(client, packet) {
    const { cameraIndex } = client.assignment;
    const camera = packet.newBoids.header.camera;
    const expectedX = cameraIndex + 10 * Math.sin(0.7) * Math.sin(1.2);
    assert.ok(Math.abs(camera.position[0] - expectedX) < 0.0001);
    assert.equal(camera.maxDepth, 936);
    assert.ok(camera.inverseProjView.every(Number.isFinite));
    if (client.received === 0) {
        assert.deepEqual(Array.from(packet.update.bytes), [255, 255, 255, 255, 255, 255]);
        assert.deepEqual(Array.from(packet.newBoids.bytes), [0, 0, 128, 128, 52, 18]);
    } else {
        assert.deepEqual(Array.from(packet.update.bytes), [0, 4, 0, 254, 0, 1]);
        assert.equal(packet.newBoids.bytes.length, 0);
    }
}

test('actual host adapter gates concurrent producers until every client is ready', { timeout: 30000 }, async t => {
    const server = await startServer(t, 20);
    const clients = Array.from({ length: 20 }, () => connect(server.port, 12, verifyNormalPacket));
    const assignments = await Promise.all(clients.map(assigned));
    assert.deepEqual(assignments.map(a => a.cameraIndex).sort((a, b) => a - b), Array.from({ length: 20 }, (_, i) => i));
    for (const client of clients.slice(0, -1)) ready(client);
    await delay(200);
    assert.ok(!server.output().includes('Streaming started'));
    for (const client of clients) assert.equal(client.received, 0);
    ready(clients.at(-1));
    await Promise.all(clients.map(client => received(client, 12)));
    assert.ok(server.output().includes('Streaming started'));
    await Promise.all(clients.map(closeClient));
});

test('post-start departure cannot reuse a camera and does not stop another producer', { timeout: 30000 }, async t => {
    const server = await startServer(t, 2);
    const clients = [connect(server.port, 12, verifyNormalPacket), connect(server.port, 12, verifyNormalPacket)];
    await Promise.all(clients.map(assigned));
    clients.forEach(ready);
    await Promise.all(clients.map(client => received(client, 4)));
    await closeClient(clients[0]);
    const extra = connect(server.port);
    await waitFor(() => extra.closed, 'late client rejection');
    assert.equal(extra.assignment, undefined);
    await received(clients[1], 12);
    await closeClient(clients[1]);
});

test('serialization failure disconnects only the affected camera', { timeout: 30000 }, async t => {
    const server = await startServer(t, 2, 'invalid');
    const clients = [connect(server.port, 12, verifyNormalPacket), connect(server.port, 12, verifyNormalPacket)];
    await Promise.all(clients.map(assigned));
    const failed = clients.find(client => client.assignment.cameraIndex === 0);
    const healthy = clients.find(client => client.assignment.cameraIndex === 1);
    clients.forEach(ready);
    await waitFor(() => failed.closed, 'invalid camera disconnection');
    assert.equal(failed.received, 2);
    assert.ok(!failed.failure);
    assert.ok(server.errors().includes('packet serialization failed'));
    await waitFor(() => server.errors().includes('firstApplicationFailure="packet serialization failed"'),
        'serialization failure cause');
    await received(healthy, 12);
    await closeClient(healthy);
});

test('rapid burst disconnects overloaded camera without interrupting another', { timeout: 30000 }, async t => {
    const server = await startServer(t, 2, 'burst');
    const clients = [connect(server.port, 0), connect(server.port, 0)];
    await Promise.all(clients.map(assigned));
    const overloaded = clients.find(client => client.assignment.cameraIndex === 0);
    const healthy = clients.find(client => client.assignment.cameraIndex === 1);
    clients.forEach(ready);
    await waitFor(() => overloaded.closed, 'overloaded camera disconnection');
    assert.ok(!overloaded.failure);
    await received(healthy, 12);
    await closeClient(healthy);
});

test('shutdown releases established connections while streaming', { timeout: 30000, skip: process.platform === 'win32' }, async t => {
    const server = await startServer(t, 2);
    const clients = [connect(server.port), connect(server.port)];
    await Promise.all(clients.map(assigned));
    clients.forEach(ready);
    await Promise.all(clients.map(client => received(client, 4)));
    server.child.kill('SIGINT');
    await Promise.all(clients.map(client => waitFor(() => client.closed, 'shutdown connection close')));
    assert.deepEqual(await server.exited, { code: 0, signal: null });
});


test('a receiver withholding acknowledgments cannot accumulate more than the configured window', { timeout: 30000 }, async t => {
    const server = await startServer(t, 2);
    const clients = [connect(server.port, 0, verifyNormalPacket, false), connect(server.port, 0, verifyNormalPacket)];
    await Promise.all(clients.map(assigned));
    clients.forEach(ready);
    await waitFor(() => clients[0].closed, 'unacknowledged client disconnection');
    assert.ok(!clients[0].failure);
    assert.ok(clients[0].received > 0 && clients[0].received <= unacknowledgedPacketLimit);
    assert.ok(server.errors().includes('unacknowledged packet limit reached'));
    const aborted = await waitFor(() => server.errors().split(/\r?\n/).slice(0, -1).find(line =>
        line.includes('event=producer-abort') && line.includes('firstApplicationFailure="unacknowledged packet limit reached"')),
        'unacknowledged window diagnostic');
    assert.ok(aborted?.includes(`outstandingPackets=${unacknowledgedPacketLimit}`));
    assert.ok(aborted?.includes(`observedSequence=${unacknowledgedPacketLimit}`));
    await received(clients[1], 12);
    await closeClient(clients[1]);
});

test('acknowledgments for a future sequence are rejected without affecting another client', { timeout: 30000 }, async t => {
    const server = await startServer(t, 2);
    const clients = [connect(server.port, 0, verifyNormalPacket, false), connect(server.port, 0, verifyNormalPacket)];
    await Promise.all(clients.map(assigned));
    clients.forEach(ready);
    await received(clients[0], 1);
    clients[0].socket.send(new Uint8Array([0x44, 0x4f, 1, 4, 7, 0, 0, 0]));
    await waitFor(() => clients[0].closed, 'invalid acknowledgment disconnection');
    assert.ok(server.errors().includes('invalid packet acknowledgment'));
    await waitFor(() => server.errors().includes('observedSequence=7'), 'invalid ACK sequence diagnostic');
    assert.ok(server.errors().includes('lastSocketQueuedSequence='));
    await received(clients[1], 12);
    await closeClient(clients[1]);
});

test('duplicate acknowledgments are rejected', { timeout: 30000 }, async t => {
    const server = await startServer(t, 1);
    const client = connect(server.port, 0, verifyNormalPacket);
    await assigned(client);
    ready(client);
    await received(client, 1);
    client.socket.send(new Uint8Array([0x44, 0x4f, 1, 4, 0, 0, 0, 0]));
    await waitFor(() => client.closed, 'duplicate acknowledgment disconnection');
    assert.ok(server.errors().includes('invalid packet acknowledgment'));
});

test('producer sequence gaps disconnect only the affected camera before the invalid packet is sent', { timeout: 30000 }, async t => {
    const server = await startServer(t, 2, 'gap');
    const clients = [connect(server.port, 0, verifyNormalPacket), connect(server.port, 0, verifyNormalPacket)];
    await Promise.all(clients.map(assigned));
    const failed = clients.find(client => client.assignment.cameraIndex === 0);
    const healthy = clients.find(client => client.assignment.cameraIndex === 1);
    clients.forEach(ready);
    await waitFor(() => failed.closed, 'producer sequence gap disconnection');
    assert.equal(failed.received, 2);
    assert.ok(!failed.failure);
    assert.ok(server.errors().includes('nonconsecutive packet sequence'));
    await received(healthy, 12);
    await closeClient(healthy);
});


test('a client may acknowledge several outstanding packets in order and continue', { timeout: 30000 }, async t => {
    const server = await startServer(t, 1);
    const client = connect(server.port, 0, verifyNormalPacket, false);
    await assigned(client);
    ready(client);
    let acknowledged = 0;
    for (let target = 2; target <= 12; target += 2) {
        await received(client, target);
        while (acknowledged < client.received) {
            const message = new Uint8Array([0x44, 0x4f, 1, 4, 0, 0, 0, 0]);
            new DataView(message.buffer).setUint32(4, acknowledged++, true);
            client.socket.send(message);
        }
    }
    assert.ok(!client.closed && !client.failure);
    await closeClient(client);
});

test('malformed acknowledgment is rejected', { timeout: 30000 }, async t => {
    const server = await startServer(t, 1);
    const client = connect(server.port, 0, verifyNormalPacket, false);
    await assigned(client);
    ready(client);
    await received(client, 1);
    client.socket.send(new Uint8Array([0x44, 0x4f, 1, 4]));
    await waitFor(() => client.closed, 'malformed acknowledgment disconnection');
    assert.ok(!client.failure);
    await waitFor(() => server.errors().includes('event=disconnected'), 'host disconnect snapshot');
    assert.ok(server.errors().includes('firstApplicationFailure="malformed packet acknowledgment"'));
    assert.ok(server.errors().includes('messageBytes=4'));
    assert.equal(server.errors().split(/\r?\n/).filter(line =>
        line.includes('component=websocket event=close')).length, 1);
    assert.ok(server.errors().includes('reason="application rejected message"'));
});

function poseMessage(values = [1, 2, 3, 0, 0, 0, 1]) {
    const bytes = new Uint8Array(32);
    bytes.set([0x44, 0x4f, 1, 5]);
    const view = new DataView(bytes.buffer);
    values.forEach((value, index) => view.setFloat32(4 + index * 4, value, true));
    return bytes;
}

for (const scenario of [
    { name: 'pose length', message: () => poseMessage().slice(0, 31), reason: 'camera pose length mismatch' },
    { name: 'nonfinite pose field', message: () => poseMessage([NaN, 2, 3, 0, 0, 0, 1]), reason: 'camera pose field not finite', field: 0 },
    { name: 'zero quaternion', message: () => poseMessage([1, 2, 3, 0, 0, 0, 0]), reason: 'camera pose quaternion invalid' },
    { name: 'overflowing quaternion norm', message: () => poseMessage([1, 2, 3, 3e38, 0, 0, 1]), reason: 'camera pose quaternion invalid' },
]) {
    test(`S1 identifies ${scenario.name} rejection without changing other clients`, { timeout: 30000 }, async t => {
        const server = await startServer(t, 2);
        const clients = [connect(server.port, 0, verifyNormalPacket), connect(server.port, 0, verifyNormalPacket)];
        await Promise.all(clients.map(assigned));
        clients.forEach(ready);
        await received(clients[0], 1);
        clients[0].socket.send(scenario.message());
        await waitFor(() => clients[0].closed, 'pose rejection');
        await waitFor(() => server.errors().includes(`firstApplicationFailure="${scenario.reason}"`), 'specific pose diagnostic');
        if (scenario.field !== undefined) assert.ok(server.errors().includes(`poseField=${scenario.field}`));
        assert.ok(server.errors().includes('acknowledgedPackets='));
        assert.ok(server.errors().includes('socketQueuedPackets='));
        await received(clients[1], 12);
        assert.ok(!clients[1].closed && !clients[1].failure);
        await closeClient(clients[1]);
    });
}

test('S1 keeps valid normalized and non-unit camera poses accepted', { timeout: 30000 }, async t => {
    const server = await startServer(t, 1);
    const client = connect(server.port, 0, verifyNormalPacket);
    await assigned(client);
    ready(client);
    await received(client, 1);
    client.socket.send(poseMessage());
    client.socket.send(poseMessage([1, 2, 3, 0, 0, 0, 2]));
    await received(client, 4);
    assert.ok(!client.closed && !client.failure);
    assert.ok(!server.errors().includes('event=rejected'));
    await closeClient(client);
    await waitFor(() => server.errors().includes('peerCloseCode=1000'), 'peer close diagnostic');
    assert.equal(server.errors().split(/\r?\n/).filter(line =>
        line.includes('component=websocket event=close')).length, 1);
});

test('S1 replaces pre-start diagnostic state when a camera is reassigned', { timeout: 30000 }, async t => {
    const server = await startServer(t, 1);
    const rejected = connect(server.port);
    await assigned(rejected);
    rejected.socket.send(new Uint8Array([0x44, 0x4f, 1, 3]));
    await waitFor(() => rejected.closed, 'pre-start invalid control rejection');
    await waitFor(() => server.errors().includes('unexpected client control type; expected READY'), 'pre-start control diagnostic');
    const replacement = connect(server.port, 0, verifyNormalPacket);
    await assigned(replacement);
    ready(replacement);
    await received(replacement, 3);
    await closeClient(replacement);
    const snapshot = await waitFor(() => server.errors().split(/\r?\n/).slice(0, -1).find(line =>
        line.includes('component=host event=disconnected client=2 ')), 'replacement disconnect snapshot');
    assert.ok(!snapshot.includes('firstApplicationFailure='));
    assert.ok(snapshot.includes('phase=streaming'));
});
