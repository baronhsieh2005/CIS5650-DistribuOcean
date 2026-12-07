import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { setImmediate as nextTurn } from 'node:timers/promises';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const { NetworkClient } = require(resolve('.xr-test/client/network/networkClient.js'));
const NativeWebSocket = globalThis.WebSocket;
const pendingPacketLimit = 8;

function deferred() {
    let resolve, reject;
    const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
    return { promise, resolve, reject };
}

class TestSocket extends EventTarget {
    static CONNECTING = 0;
    static OPEN = 1;
    static CLOSING = 2;
    static CLOSED = 3;
    static latest;

    constructor() {
        super();
        this.readyState = TestSocket.CONNECTING;
        this.bufferedAmount = 0;
        this.sent = [];
        this.sendFailure = undefined;
        TestSocket.latest = this;
    }

    open() {
        this.readyState = TestSocket.OPEN;
        this.dispatchEvent(new Event('open'));
    }

    send(message) {
        assert.equal(this.readyState, TestSocket.OPEN);
        if (this.sendFailure) throw this.sendFailure;
        this.sent.push([...new Uint8Array(message)]);
    }

    receive(message) {
        this.dispatchEvent(new MessageEvent('message', { data: message }));
    }

    close() { this.readyState = TestSocket.CLOSING; }

    finishClose(code, reason, wasClean) {
        this.readyState = TestSocket.CLOSED;
        const event = new Event('close');
        Object.assign(event, { code, reason, wasClean });
        this.dispatchEvent(event);
    }
}

function assignment() {
    const buffer = new ArrayBuffer(16);
    new Uint8Array(buffer).set([68, 79, 1, 1]);
    const view = new DataView(buffer);
    view.setUint32(4, 0, true);
    view.setUint32(8, 257, true);
    view.setUint32(12, 1, true);
    return buffer;
}

function packet(sequence, byteLength = 92) {
    const buffer = new ArrayBuffer(byteLength);
    const view = new DataView(buffer);
    view.setUint32(0, sequence, true);
    for (let i = 0; i < 4; ++i) view.setFloat32(24 + (i * 5) * 4, 1, true);
    view.setFloat32(88, 936, true);
    return buffer;
}

function makeClient(t, callbacks = {}) {
    globalThis.WebSocket = TestSocket;
    t.after(() => { globalThis.WebSocket = NativeWebSocket; });
    const events = [];
    const closed = [];
    const sequences = [];
    const client = new NetworkClient('ws://127.0.0.1:8765', {
        onAssignment: async () => {},
        onStarted: () => {},
        onPacket: async value => { sequences.push(value.update.header.sequence); },
        onClosed: reason => closed.push(reason),
        onDiagnostic: event => events.push(event),
        ...callbacks,
    });
    const socket = TestSocket.latest;
    socket.open();
    return { client, socket, events, closed, sequences };
}

async function enterStreaming(socket) {
    socket.receive(assignment());
    await nextTurn();
    assert.deepEqual(socket.sent[0], [68, 79, 1, 2]);
    socket.receive(new Uint8Array([68, 79, 1, 3]).buffer);
}

test('startup observations follow the existing initialization barrier and START', async t => {
    const gate = deferred();
    const { client, socket, events } = makeClient(t, { onAssignment: () => gate.promise });
    socket.receive(assignment());
    await nextTurn();
    assert.deepEqual(events.map(event => event.type), ['socket-open', 'assignment']);
    assert.deepEqual(socket.sent, []);
    assert.deepEqual([events[1].cameraIndex, events[1].slotCapacity, events[1].expectedClients], [0, 257, 1]);
    assert.equal(events[1].state.phase, 'initializing');
    gate.resolve();
    await nextTurn();
    socket.receive(new Uint8Array([68, 79, 1, 3]).buffer);
    assert.deepEqual(events.map(event => event.type), ['socket-open', 'assignment', 'initialization-complete', 'ready-sent', 'start-received']);
    assert.equal(events[3].state.phase, 'ready');
    assert.equal(events[4].state.phase, 'streaming');
    assert.ok(events.every((event, index) => Number.isFinite(event.time) && (index === 0 || event.time >= events[index - 1].time)));
    client.close();
});

test('packet diagnostics keep receive, parse, callback completion and ACK distinct', async t => {
    const gate = deferred();
    const { client, socket, events } = makeClient(t, { onPacket: () => gate.promise });
    await enterStreaming(socket);
    socket.bufferedAmount = 8;
    socket.receive(packet(0));
    const packetEvents = () => events.filter(event => event.type.startsWith('packet-') || event.type === 'simulation-received' || event.type === 'ack-sent');
    assert.deepEqual(packetEvents().map(event => event.type), ['simulation-received', 'packet-queued', 'packet-parsed', 'packet-callback-started']);
    assert.equal(packetEvents()[0].rawSequence, 0);
    assert.equal(packetEvents()[0].byteLength, 92);
    assert.equal(packetEvents()[0].state.socketBufferedBytes, 8);
    assert.equal(packetEvents()[3].state.processingSequence, 0);
    assert.equal(socket.sent.length, 1);
    gate.resolve();
    await nextTurn();
    assert.deepEqual(packetEvents().map(event => event.type), ['simulation-received', 'packet-queued', 'packet-parsed', 'packet-callback-started', 'packet-callback-completed', 'ack-sent']);
    assert.deepEqual(socket.sent[1], [68, 79, 1, 4, 0, 0, 0, 0]);
    assert.equal(packetEvents().at(-1).state.nextExpectedSequence, 1);
    client.close();
});

test('window plus one pending packet records the pre-close queue and still closes without a late ACK', async t => {
    const gate = deferred();
    const { client, socket, events, closed } = makeClient(t, { onPacket: () => gate.promise });
    await enterStreaming(socket);
    for (let sequence = 0; sequence <= pendingPacketLimit; ++sequence) socket.receive(packet(sequence));
    assert.ok(client.closed);
    assert.deepEqual(closed, ['Client pending packet limit reached']);
    assert.equal(events.filter(event => event.type === 'simulation-received').length, pendingPacketLimit + 1);
    assert.equal(events.filter(event => event.type === 'packet-queued').length, pendingPacketLimit);
    assert.equal(Math.max(...events.filter(event => event.type === 'packet-queued').map(event =>
        event.state.queuedPackets + Number(event.state.processingPacket))), pendingPacketLimit);
    const close = events.find(event => event.type === 'client-close');
    assert.deepEqual(close.state, {
        phase: 'streaming', queuedPackets: pendingPacketLimit - 1, processingPacket: true, processingSequence: 0,
        nextExpectedSequence: 0, socketReadyState: TestSocket.OPEN, socketBufferedBytes: 0,
    });
    gate.resolve();
    await nextTurn();
    assert.equal(events.filter(event => event.type === 'ack-sent').length, 0);
    assert.equal(socket.sent.length, 1);
    assert.equal(events.find(event => event.type === 'packet-callback-completed').state.phase, 'closed');
});

test('actual close details remain observable after an earlier application stop', t => {
    const { client, socket, events, closed } = makeClient(t);
    client.close('GPU device lost');
    client.close('Later cleanup');
    socket.finishClose(1000, 'peer finished', true);
    assert.deepEqual(closed, ['GPU device lost']);
    assert.equal(events.filter(event => event.type === 'client-close').length, 1);
    const close = events.find(event => event.type === 'socket-close');
    assert.deepEqual([close.code, close.reason, close.wasClean], [1000, 'peer finished', true]);
    assert.equal(close.state.phase, 'closed');
    assert.equal(events.find(event => event.type === 'client-close').state.phase, 'awaitingAssignment');
});

test('socket error and abnormal close are separate observations without replacing the first reason', t => {
    const { socket, events, closed } = makeClient(t);
    socket.dispatchEvent(new Event('error'));
    socket.finishClose(1006, '', false);
    assert.deepEqual(closed, ['WebSocket connection error']);
    assert.deepEqual(events.map(event => event.type), ['socket-open', 'socket-error', 'client-close', 'socket-close']);
    assert.deepEqual([events[3].code, events[3].reason, events[3].wasClean], [1006, '', false]);
});

test('invalid sequence is parsed but never reported as processed or acknowledged', async t => {
    const { socket, events, closed, sequences } = makeClient(t);
    await enterStreaming(socket);
    socket.receive(packet(2));
    assert.deepEqual(closed, ['Expected network packet 0, received 2']);
    assert.deepEqual(sequences, []);
    assert.equal(events.find(event => event.type === 'simulation-received').rawSequence, 2);
    assert.equal(events.find(event => event.type === 'packet-parsed').sequence, 2);
    assert.equal(events.some(event => event.type === 'packet-callback-started' || event.type === 'ack-sent'), false);
    assert.equal(events.find(event => event.type === 'client-close').state.processingSequence, 2);
});

test('malformed payload length is received but never reported as parsed', async t => {
    const { socket, events, closed } = makeClient(t);
    await enterStreaming(socket);
    socket.receive(packet(0, 93));
    assert.deepEqual(closed, ['Invalid network message payload lengths']);
    assert.equal(events.find(event => event.type === 'simulation-received').byteLength, 93);
    assert.equal(events.some(event => event.type === 'packet-parsed' || event.type === 'ack-sent'), false);
});

test('packet callback rejection records its in-flight sequence without completion or ACK', async t => {
    const { socket, events, closed } = makeClient(t, { onPacket: async () => { throw new Error('decode rejected'); } });
    await enterStreaming(socket);
    socket.receive(packet(0));
    await nextTurn();
    assert.deepEqual(closed, ['decode rejected']);
    assert.equal(events.some(event => event.type === 'packet-callback-completed' || event.type === 'ack-sent'), false);
    assert.equal(events.find(event => event.type === 'client-close').state.processingSequence, 0);
    assert.equal(socket.sent.length, 1);
});

test('pose observations occur only after a permitted successful send', async t => {
    const { client, socket, events } = makeClient(t);
    const pose = { transform: { position: { x: 1, y: 2, z: 3 }, orientation: { x: 0, y: 0, z: 0, w: 1 } } };
    client.sendCameraPose(pose);
    assert.equal(events.some(event => event.type === 'pose-sent'), false);
    await enterStreaming(socket);
    client.sendCameraPose(pose);
    assert.equal(events.filter(event => event.type === 'pose-sent').length, 1);
    assert.equal(socket.sent.at(-1).length, 32);
    socket.sendFailure = new Error('send failed');
    assert.throws(() => client.sendCameraPose(pose), /send failed/);
    assert.equal(events.filter(event => event.type === 'pose-sent').length, 1);
    client.close();
});

test('a failed ACK send is not counted as an acknowledgment', async t => {
    const gate = deferred();
    const { socket, events, closed } = makeClient(t, { onPacket: () => gate.promise });
    await enterStreaming(socket);
    socket.receive(packet(0));
    socket.sendFailure = new Error('ACK send failed');
    gate.resolve();
    await nextTurn();
    assert.deepEqual(closed, ['ACK send failed']);
    assert.equal(events.filter(event => event.type === 'packet-callback-completed').length, 1);
    assert.equal(events.some(event => event.type === 'ack-sent'), false);
    assert.equal(events.find(event => event.type === 'client-close').state.nextExpectedSequence, 0);
});

test('throwing diagnostic observers do not prevent READY, decoding, ACK or normal closure', async t => {
    let observations = 0;
    const { client, socket, closed, sequences } = makeClient(t, { onDiagnostic: () => {
        ++observations;
        throw new Error('observer failed');
    } });
    await enterStreaming(socket);
    socket.receive(packet(0));
    await nextTurn();
    assert.deepEqual(sequences, [0]);
    assert.equal(socket.sent.length, 2);
    assert.deepEqual(closed, []);
    assert.ok(observations > 0);
    client.close('Client disconnected');
    assert.deepEqual(closed, ['Client disconnected']);
});

test('cancelled assignment still cannot send a late READY', async t => {
    const gate = deferred();
    const { client, socket, events } = makeClient(t, { onAssignment: () => gate.promise });
    socket.receive(assignment());
    client.close('Client disconnected');
    gate.resolve();
    await nextTurn();
    assert.deepEqual(socket.sent, []);
    assert.equal(events.some(event => event.type === 'ready-sent'), false);
    assert.equal(events.find(event => event.type === 'initialization-complete').state.phase, 'closed');
});
