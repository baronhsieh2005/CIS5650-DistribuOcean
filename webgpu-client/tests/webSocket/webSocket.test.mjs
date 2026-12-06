import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { createConnection } from 'node:net';
import { resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const { receiveNetworkMessage } = require(resolve('.websocket-test/client/packetWire.js'));
const { setNetworkPacketCallback } = require(resolve('.websocket-test/client/cudaPacket.js'));
const slotCapacity = 20_000;
const executable = resolve(process.env.WEBSOCKET_TEST_SERVER ?? (process.platform === 'win32'
    ? '.websocket-test/build/Release/webSocketTestServer.exe'
    : '.websocket-test/build/webSocketTestServer'));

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

async function startServer(t, mode = 'normal') {
    const child = spawn(executable, ['0', mode], { windowsHide: true });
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
    return {
        port: Number(match[1]),
        exited,
        output: () => output,
        errors: () => errors,
    };
}

function connect(port) {
    const socket = new WebSocket(`ws://127.0.0.1:${port}`);
    socket.binaryType = 'arraybuffer';
    const client = { socket, packets: [], sizes: [], failure: undefined, closed: false };
    socket.addEventListener('message', event => {
        try {
            assert.ok(event.data instanceof ArrayBuffer);
            let packet;
            setNetworkPacketCallback(value => { packet = value; });
            receiveNetworkMessage(event.data, slotCapacity);
            assert.ok(packet);
            client.packets.push(packet);
            client.sizes.push(event.data.byteLength);
        } catch (error) {
            client.failure = error;
        }
    });
    socket.addEventListener('error', () => { client.socketError = true; });
    socket.addEventListener('close', event => {
        client.closed = true;
        client.closeCode = event.code;
    });
    return client;
}

async function verifyPackets(client) {
    await waitFor(() => {
        if (client.failure) {
            throw client.failure;
        }
        if (client.closed || client.socketError) {
            throw new Error(`Client failed before packet verification: ${client.closeCode}`);
        }
        return client.packets.length >= 3;
    }, 'three binary messages');
    const [empty, ordinary, maximum] = client.packets;
    const clientId = empty.newBoids.header.camera.position[0];
    assert.deepEqual(client.sizes, [92, 110, 240092]);
    assert.deepEqual(client.packets.map(packet => packet.update.header.sequence), [0, 1, 2]);
    for (const packet of client.packets) {
        assert.equal(packet.update.header.sequence, packet.newBoids.header.sequence);
        assert.deepEqual(packet.newBoids.header.camera.position, [clientId, -2.5, 3.75]);
        assert.equal(packet.newBoids.header.camera.maxDepth, 936);
        assert.deepEqual(Array.from(packet.newBoids.header.camera.inverseProjView),
            Array.from({ length: 16 }, (_, i) => i + 1));
    }
    assert.equal(empty.update.bytes.length, 0);
    assert.equal(empty.newBoids.bytes.length, 0);
    assert.deepEqual(Array.from(ordinary.update.bytes), [0x00, 0x04, 0x00, 0xfe, 0x00, 0x01]);
    assert.deepEqual(Array.from(ordinary.newBoids.bytes),
        [0x00, 0x00, 0x80, 0x40, 0x34, 0x12, 0x01, 0x80, 0x55, 0xaa, 0x78, 0x56]);
    assert.equal(maximum.update.bytes.length, slotCapacity * 6);
    assert.equal(maximum.newBoids.bytes.length, slotCapacity * 6);
    assert.ok(maximum.update.bytes.every(value => value === 0x35));
    assert.ok(maximum.newBoids.bytes.every(value => value === 0xa7));
    return clientId;
}

async function closeClient(client) {
    client.socket.close(1000);
    await waitFor(() => client.closed, 'client close');
    assert.equal(client.closeCode, 1000);
}

test('one client receives complete ordered N1 packets through the existing parser', { timeout: 30000 }, async t => {
    const server = await startServer(t);
    const client = connect(server.port);
    assert.equal(await verifyPackets(client), 1);
    await closeClient(client);
    await waitFor(() => server.output().includes('Disconnected 1'), 'disconnect callback');
    const closed = await waitFor(() => server.errors().split(/\r?\n/).slice(0, -1).find(line =>
        line.includes('component=websocket event=close client=1 ')), 'transport close diagnostic');
    assert.ok(closed.includes('reason="peer WebSocket close frame"'));
    assert.ok(closed.includes('peerCloseCode=1000'));
    assert.ok(closed.includes('errorCategory='));
    assert.ok(closed.includes('errorValue='));
    assert.ok(closed.includes('errorMessage='));
    const writes = Number(closed.match(/writtenMessages=(\d+)/)?.[1]);
    assert.ok(writes >= 2 && writes <= 3, 'the final write callback may race the peer close');
    assert.equal(server.errors().split(/\r?\n/).filter(line =>
        line.includes('component=websocket event=close client=1 ')).length, 1);
});

test('twenty concurrent clients receive independent ordered messages', { timeout: 30000 }, async t => {
    const server = await startServer(t);
    const clients = Array.from({ length: 20 }, () => connect(server.port));
    const ids = await Promise.all(clients.map(verifyPackets));
    assert.deepEqual(ids.sort((a, b) => a - b), Array.from({ length: 20 }, (_, i) => i + 1));
    await Promise.all(clients.map(closeClient));
    await waitFor(() => (server.output().match(/Disconnected \d+/g) ?? []).length === 20, 'all disconnect callbacks');
});

test('queue overflow closes only the affected session without accepting another delta', { timeout: 30000 }, async t => {
    const server = await startServer(t, 'overflow');
    const first = connect(server.port);
    assert.equal(await verifyPackets(first), 1);
    const overloaded = connect(server.port);
    await waitFor(() => overloaded.closed, 'overloaded client close');
    await waitFor(() => server.output().includes('Overflow isolated 2'), 'queue limit verification');
    await waitFor(() => server.errors().includes('reason="outgoing message queue limit reached"'), 'outgoing queue diagnostic');
    assert.equal(server.errors().split(/\r?\n/).filter(line =>
        line.includes('component=websocket event=close client=2 ')).length, 1);
    assert.notEqual(overloaded.closeCode, 1000);
    assert.equal(first.socket.readyState, WebSocket.OPEN);
    const third = connect(server.port);
    assert.equal(await verifyPackets(third), 3);
    await Promise.all([closeClient(first), closeClient(third)]);
});

test('unsupported inbound messages close only their session', { timeout: 30000 }, async t => {
    const server = await startServer(t);
    const client = connect(server.port);
    assert.equal(await verifyPackets(client), 1);
    client.socket.send(new Uint8Array([1]));
    await waitFor(() => client.closed, 'unexpected message close');
    assert.notEqual(client.closeCode, 1000);
    await waitFor(() => server.errors().includes('unexpected application message'), 'unexpected message log');
    const next = connect(server.port);
    assert.equal(await verifyPackets(next), 2);
    await closeClient(next);
});

test('server shutdown closes connected clients and incomplete handshakes', { timeout: 30000 }, async t => {
    const server = await startServer(t, 'shutdown');
    const incomplete = createConnection({ host: '127.0.0.1', port: server.port });
    let incompleteConnected = false;
    let incompleteClosed = false;
    incomplete.on('connect', () => { incompleteConnected = true; });
    incomplete.on('close', () => { incompleteClosed = true; });
    incomplete.on('error', () => {});
    t.after(() => incomplete.destroy());
    await waitFor(() => incompleteConnected, 'TCP connection without WebSocket handshake');
    const client = connect(server.port);
    await verifyPackets(client);
    await waitFor(() => client.closed && incompleteClosed, 'all sockets closed');
    assert.deepEqual(await server.exited, { code: 0, signal: null });
    assert.equal((server.output().match(/^Connected \d+$/gm) ?? []).length, 1);
    assert.equal((server.output().match(/^Disconnected \d+$/gm) ?? []).length, 1);
    assert.ok(server.output().includes('Server stopped'));
});

test('S1 reports handshake errors and preserves subsequent connections', { timeout: 30000 }, async t => {
    const server = await startServer(t);
    const malformed = createConnection({ host: '127.0.0.1', port: server.port });
    let closed = false;
    malformed.on('connect', () => malformed.write('GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n'));
    malformed.on('data', () => {});
    malformed.on('close', () => { closed = true; });
    malformed.on('error', () => {});
    t.after(() => malformed.destroy());
    await waitFor(() => closed, 'rejected handshake');
    const failed = await waitFor(() => server.errors().split(/\r?\n/).slice(0, -1).find(line =>
        line.includes('reason="WebSocket handshake failed"')), 'handshake diagnostic');
    assert.ok(failed.includes('connected=0'));
    assert.ok(failed.includes('errorCategory='));
    assert.ok(failed.includes('errorValue='));
    assert.ok(failed.includes('errorMessage='));
    assert.ok(!server.output().includes('Disconnected 1'));
    const healthy = connect(server.port);
    assert.equal(await verifyPackets(healthy), 2);
    await closeClient(healthy);
});
