import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const { isSessionControl, parseSessionControl, createReadyMessage } = require(resolve('.session-test/client/sessionWire.js'));
const { receiveNetworkMessage } = require(resolve('.session-test/client/packetWire.js'));
const { setNetworkPacketCallback } = require(resolve('.session-test/client/cudaPacket.js'));
const executable = resolve(process.env.NETWORK_SESSION_TEST_SERVER ?? (process.platform === 'win32'
    ? '.session-test/build/Release/networkSessionTestServer.exe'
    : '.session-test/build/networkSessionTestServer'));

async function waitFor(condition, description) {
    const deadline = Date.now() + 8000;
    while (Date.now() < deadline) {
        const result = condition();
        if (result) {
            return result;
        }
        await delay(10);
    }
    throw new Error(`Timed out waiting for ${description}`);
}

async function startServer(t, count) {
    const child = spawn(executable, ['0', String(count)], { windowsHide: true });
    let output = '';
    let errors = '';
    let spawnError;
    child.stdout.on('data', data => { output += data.toString(); });
    child.stderr.on('data', data => { errors += data.toString(); });
    child.on('error', error => { spawnError = error; });
    const exited = new Promise(resolveExit => child.once('close', (code, signal) => resolveExit({ code, signal })));
    t.after(async () => {
        if (child.exitCode === null && child.signalCode === null && !spawnError) {
            child.kill();
        }
        await exited;
    });
    const match = await waitFor(() => {
        if (spawnError) {
            throw spawnError;
        }
        if (child.exitCode !== null || child.signalCode !== null) {
            throw new Error(`Server stopped unexpectedly: ${output}\n${errors}`);
        }
        return output.match(/Listening on 127\.0\.0\.1:(\d+)\r?\n/);
    }, 'server startup');
    return { port: Number(match[1]), output: () => output };
}

function connect(port) {
    const socket = new WebSocket(`ws://127.0.0.1:${port}`);
    socket.binaryType = 'arraybuffer';
    const client = { socket, assignment: undefined, ready: false, started: false, packets: [], closed: false, events: [] };
    socket.addEventListener('message', event => {
        try {
            assert.ok(event.data instanceof ArrayBuffer);
            if (isSessionControl(event.data)) {
                const control = parseSessionControl(event.data);
                if (control.type === 'assignment') {
                    assert.equal(client.assignment, undefined);
                    assert.equal(client.started, false);
                    client.assignment = control;
                } else {
                    assert.ok(client.assignment && client.ready && !client.started);
                    client.started = true;
                }
                client.events.push(control.type);
                return;
            }
            assert.ok(client.assignment && client.started);
            let packet;
            setNetworkPacketCallback(value => { packet = value; });
            receiveNetworkMessage(event.data, client.assignment.slotCapacity);
            assert.ok(packet);
            client.packets.push(packet);
            client.events.push(`packet ${packet.update.header.sequence}`);
        } catch (error) {
            client.failure = error;
        }
    });
    socket.addEventListener('close', () => { client.closed = true; });
    socket.addEventListener('error', () => {});
    return client;
}

async function assigned(client) {
    return waitFor(() => {
        if (client.failure) throw client.failure;
        if (client.closed) throw new Error('Client closed before assignment');
        return client.assignment;
    }, 'camera assignment');
}

function ready(client) {
    assert.ok(client.assignment && !client.started);
    client.ready = true;
    client.socket.send(createReadyMessage());
}

async function verifyPackets(client) {
    await waitFor(() => {
        if (client.failure) throw client.failure;
        if (client.closed) throw new Error('Client closed before streaming');
        return client.packets.length === 2;
    }, 'two post-start packets');
    assert.deepEqual(client.events, ['assignment', 'start', 'packet 0', 'packet 1']);
    const { cameraIndex, slotCapacity } = client.assignment;
    assert.equal(slotCapacity, 20000);
    for (const packet of client.packets) {
        assert.deepEqual(packet.newBoids.header.camera.position, [cameraIndex, -2.5, 3.75]);
        assert.equal(packet.newBoids.header.camera.maxDepth, 936);
        assert.equal(packet.update.header.sequence, packet.newBoids.header.sequence);
    }
    assert.deepEqual(Array.from(client.packets[0].newBoids.bytes), [0, 0, 128, 128, 52, 18]);
    assert.equal(client.packets[0].update.bytes.length, 0);
    assert.deepEqual(Array.from(client.packets[1].update.bytes), [0, 4, 0, 254, 0, 1]);
    assert.equal(client.packets[1].newBoids.bytes.length, 0);
}

async function closeClient(client) {
    client.socket.close(1000);
    await waitFor(() => client.closed, 'client close');
}

async function verifyWaiting(server, clients) {
    await delay(100);
    assert.ok(!server.output().includes('Streaming started'));
    for (const client of clients) {
        if (client.failure) throw client.failure;
        assert.equal(client.started, false);
        assert.equal(client.packets.length, 0);
    }
}

test('streaming waits for every assigned participant to explicitly become ready', { timeout: 30000 }, async t => {
    const server = await startServer(t, 2);
    const first = connect(server.port);
    assert.deepEqual(await assigned(first), { type: 'assignment', cameraIndex: 0, slotCapacity: 20000, expectedClients: 2 });
    ready(first);
    await waitFor(() => server.output().includes('Ready 1'), 'first readiness');
    await verifyWaiting(server, [first]);
    const second = connect(server.port);
    assert.equal((await assigned(second)).cameraIndex, 1);
    await verifyWaiting(server, [first, second]);
    ready(second);
    await Promise.all([verifyPackets(first), verifyPackets(second)]);
    assert.equal((server.output().match(/Streaming started/g) ?? []).length, 1);
    await Promise.all([closeClient(first), closeClient(second)]);
});

test('pre-start disconnect frees assignment but not readiness; full session rejects extras', { timeout: 30000 }, async t => {
    const server = await startServer(t, 2);
    const first = connect(server.port);
    await assigned(first);
    const second = connect(server.port);
    await assigned(second);
    ready(first);
    await waitFor(() => server.output().includes('Ready 1'), 'first readiness');
    const extra = connect(server.port);
    await waitFor(() => extra.closed, 'full session rejection');
    assert.equal(extra.assignment, undefined);
    await closeClient(first);
    await waitFor(() => server.output().includes('Disconnected 1'), 'vacated slot');
    const replacement = connect(server.port);
    assert.equal((await assigned(replacement)).cameraIndex, 0);
    ready(second);
    await waitFor(() => server.output().includes('Ready 2'), 'second readiness');
    await verifyWaiting(server, [second, replacement]);
    ready(replacement);
    await Promise.all([verifyPackets(second), verifyPackets(replacement)]);
    await Promise.all([closeClient(second), closeClient(replacement)]);
});

test('post-start disconnection does not recycle camera or admit late arrivals', { timeout: 30000 }, async t => {
    const server = await startServer(t, 2);
    const first = connect(server.port);
    const second = connect(server.port);
    await Promise.all([assigned(first), assigned(second)]);
    ready(first);
    ready(second);
    await Promise.all([verifyPackets(first), verifyPackets(second)]);
    await closeClient(first);
    const late = connect(server.port);
    await waitFor(() => late.closed, 'late arrival rejection');
    assert.equal(late.assignment, undefined);
    assert.equal(second.socket.readyState, WebSocket.OPEN);
    await closeClient(second);
    const afterAllLeave = connect(server.port);
    await waitFor(() => afterAllLeave.closed, 'rejection after all leave');
    assert.equal(afterAllLeave.assignment, undefined);
    assert.equal((server.output().match(/Streaming started/g) ?? []).length, 1);
});

test('invalid ready and text messages close the affected client; no false readiness', { timeout: 30000 }, async t => {
    const server = await startServer(t, 1);
    const malformed = [new Uint8Array([0x44, 0x4f, 2, 2]), new Uint8Array([0x44, 0x4f, 1, 3]),
        new Uint8Array([0x44, 0x4f, 1, 2, 0]), 'ready'];
    for (const message of malformed) {
        const client = connect(server.port);
        assert.equal((await assigned(client)).cameraIndex, 0);
        client.socket.send(message);
        await waitFor(() => client.closed, 'invalid control rejection');
        assert.equal(client.started, false);
        assert.equal(client.packets.length, 0);
    }
    assert.ok(!server.output().includes('Ready '));
    const valid = connect(server.port);
    await assigned(valid);
    ready(valid);
    await verifyPackets(valid);
    await closeClient(valid);
});

test('twenty independent assignments and synchronized initial packets', { timeout: 30000 }, async t => {
    const server = await startServer(t, 20);
    const clients = Array.from({ length: 20 }, () => connect(server.port));
    const assignments = await Promise.all(clients.map(assigned));
    assert.deepEqual(assignments.map(value => value.cameraIndex).sort((a, b) => a - b), Array.from({ length: 20 }, (_, i) => i));
    assert.ok(assignments.every(value => value.expectedClients === 20));
    clients.slice(0, 19).forEach(ready);
    await waitFor(() => (server.output().match(/^Ready \d+\r?$/gm) ?? []).length === 19, 'nineteen ready participants');
    await verifyWaiting(server, clients);
    ready(clients[19]);
    await Promise.all(clients.map(verifyPackets));
    await Promise.all(clients.map(closeClient));
});

test('control parser rejects malformed frames and does not mistake valid N1 lengths for controls', () => {
    assert.deepEqual(Array.from(createReadyMessage()), [0x44, 0x4f, 1, 2]);
    assert.deepEqual(parseSessionControl(new Uint8Array([0x44, 0x4f, 1, 3]).buffer), { type: 'start' });
    const assignment = new Uint8Array([0x44, 0x4f, 1, 1, 1, 0, 0, 0, 0x20, 0x4e, 0, 0, 2, 0, 0, 0]);
    assert.deepEqual(parseSessionControl(assignment.buffer), { type: 'assignment', cameraIndex: 1, slotCapacity: 20000, expectedClients: 2 });
    for (const malformed of [new Uint8Array([]), new Uint8Array([0x44, 0x4f, 2, 3]),
        createReadyMessage(), new Uint8Array([0x44, 0x4f, 1, 3, 0]), assignment.slice(0, 15)]) {
        assert.throws(() => parseSessionControl(malformed.buffer), RangeError);
    }
    const badCamera = assignment.slice();
    badCamera[4] = 2;
    assert.throws(() => parseSessionControl(badCamera.buffer), RangeError);
    const badCapacity = assignment.slice();
    badCapacity[8] = 0;
    badCapacity[9] = 0;
    assert.throws(() => parseSessionControl(badCapacity.buffer), RangeError);
    const packet = new Uint8Array(92);
    packet.set([0x44, 0x4f, 1, 3]);
    assert.equal(isSessionControl(packet.buffer), false);
});
