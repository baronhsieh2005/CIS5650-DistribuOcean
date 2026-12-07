import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const { NetworkClient } = require(resolve('.network-client-test/client/network/networkClient.js'));
const { createNetworkDecoder, decodeNetworkPacket } = require(resolve('.network-client-test/client/renderers/networkDecoder.js'));
const { createReadyMessage, createPacketAcknowledgment } = require(resolve('.network-client-test/client/network/sessionWire.js'));
const NativeWebSocket = globalThis.WebSocket;
// The current repository deliberately uses an eight-packet pending window.
const pendingPacketLimit = 8;

globalThis.GPUBufferUsage = { STORAGE: 1, VERTEX: 2, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 16 };
globalThis.GPUShaderStage = { COMPUTE: 1 };

function deferred() {
    let resolve, reject;
    const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
    return { promise, resolve, reject };
}

async function waitFor(condition, description, timeout = 10000) {
    const deadline = Date.now() + timeout;
    while (Date.now() < deadline) {
        if (condition()) return;
        await delay(5);
    }
    throw new Error(`Timed out waiting for ${description}`);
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
        this.sent = [];
        TestSocket.latest = this;
    }

    open() {
        this.readyState = TestSocket.OPEN;
        this.dispatchEvent(new Event('open'));
    }

    send(message) {
        assert.equal(this.readyState, TestSocket.OPEN);
        this.sent.push([...new Uint8Array(message)]);
    }

    receive(message) {
        this.dispatchEvent(new MessageEvent('message', { data: message }));
    }

    close() {
        this.readyState = TestSocket.CLOSED;
        this.dispatchEvent(new Event('close'));
    }
}

function assignment(camera = 0, capacity = 257, count = 1) {
    const buffer = new ArrayBuffer(16);
    new Uint8Array(buffer).set([68, 79, 1, 1]);
    const view = new DataView(buffer);
    view.setUint32(4, camera, true);
    view.setUint32(8, capacity, true);
    view.setUint32(12, count, true);
    return buffer;
}

function start() { return new Uint8Array([68, 79, 1, 3]).buffer; }

function packet(sequence) {
    const buffer = new ArrayBuffer(92);
    const view = new DataView(buffer);
    view.setUint32(0, sequence, true);
    for (let i = 0; i < 4; ++i) view.setFloat32(24 + (i * 5) * 4, 1, true);
    view.setFloat32(88, 936, true);
    return buffer;
}

function makeClient(t, callbacks = {}) {
    globalThis.WebSocket = TestSocket;
    t.after(() => { globalThis.WebSocket = NativeWebSocket; });
    const closed = [];
    const sequences = [];
    const client = new NetworkClient('ws://127.0.0.1:8765', {
        onAssignment: async () => {},
        onStarted: () => {},
        onPacket: async value => { sequences.push(value.update.header.sequence); },
        onClosed: reason => closed.push(reason),
        ...callbacks,
    });
    const socket = TestSocket.latest;
    socket.open();
    assert.equal(socket.binaryType, 'arraybuffer');
    return { client, socket, closed, sequences };
}

async function enterStreaming(socket) {
    socket.receive(assignment());
    await waitFor(() => socket.sent.length === 1, 'READY');
    assert.deepEqual(socket.sent[0], [...createReadyMessage()]);
    socket.receive(start());
}

function makeGpu() {
    const scopes = [];
    const pipelines = [];
    const writes = [];
    let submissions = 0;
    let fence = Promise.resolve();
    let failure = null;
    let shaderErrors = [];
    const device = {
        createBuffer: descriptor => ({ ...descriptor, destroy() {} }),
        createBindGroupLayout: () => ({}),
        createPipelineLayout: () => ({}),
        createBindGroup: () => ({}),
        createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: shaderErrors }) }),
        createComputePipelineAsync: async descriptor => { pipelines.push(descriptor.compute.entryPoint); return {}; },
        pushErrorScope: filter => scopes.push(filter),
        popErrorScope: async () => { assert.ok(scopes.length); return scopes.pop() === 'validation' ? failure : null; },
        queue: {
            writeBuffer: (...args) => writes.push(args),
            submit: () => { ++submissions; },
            onSubmittedWorkDone: () => fence,
        },
        createCommandEncoder: () => ({
            beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
            finish: () => ({}),
        }),
    };
    return { device, scopes, pipelines, writes, submissions: () => submissions,
        setFence: value => { fence = value; }, setFailure: value => { failure = value; },
        setShaderErrors: value => { shaderErrors = value; } };
}

test('READY waits for assignment initialization; START and packets follow', async t => {
    const init = deferred();
    let started = false;
    const { socket, sequences, client } = makeClient(t, {
        onAssignment: async value => { assert.equal(value.slotCapacity, 257); await init.promise; },
        onStarted: () => { started = true; },
    });
    socket.receive(assignment());
    await delay(5);
    assert.equal(socket.sent.length, 0);
    init.resolve();
    await waitFor(() => socket.sent.length === 1, 'READY');
    socket.receive(start());
    assert.ok(started);
    socket.receive(packet(0));
    await waitFor(() => socket.sent.length === 2, 'ACK');
    assert.deepEqual(sequences, [0]);
    assert.deepEqual(socket.sent[1], [...createPacketAcknowledgment(0)]);
    client.close();
});

test('the configured pending window is consumed serially with ACK only after completion', async t => {
    const gates = Array.from({ length: pendingPacketLimit }, deferred);
    const calls = [];
    const { socket, client } = makeClient(t, { onPacket: async value => {
        const sequence = value.update.header.sequence;
        calls.push(sequence);
        await gates[sequence].promise;
    } });
    await enterStreaming(socket);
    for (let i = 0; i < pendingPacketLimit; ++i) socket.receive(packet(i));
    assert.deepEqual(calls, [0]);
    assert.equal(socket.sent.length, 1);
    for (let i = 0; i < pendingPacketLimit; ++i) {
        gates[i].resolve();
        await waitFor(() => socket.sent.length === i + 2, 'ordered ACK');
        assert.deepEqual(socket.sent[i + 1], [...createPacketAcknowledgment(i)]);
        assert.deepEqual(calls, Array.from({ length: Math.min(i + 2, pendingPacketLimit) }, (_, j) => j));
    }
    client.close();
});

test('window plus one outstanding packet closes the session without acknowledging pending work', async t => {
    const gate = deferred();
    const { socket, client, closed } = makeClient(t, { onPacket: () => gate.promise });
    await enterStreaming(socket);
    for (let i = 0; i <= pendingPacketLimit; ++i) socket.receive(packet(i));
    assert.ok(client.closed);
    assert.match(closed[0], /pending packet limit/);
    gate.resolve();
    await delay(5);
    assert.equal(socket.sent.length, 1);
});

test('invalid phase or nonbinary control message closes before packet processing', async t => {
    for (const message of [start(), packet(0), 'unexpected text', new Uint8Array([68, 79, 1, 99]).buffer]) {
        const { socket, sequences, client } = makeClient(t);
        socket.receive(message);
        assert.ok(client.closed);
        assert.deepEqual(sequences, []);
        assert.deepEqual(socket.sent, []);
    }
    const { socket, client } = makeClient(t);
    socket.receive(assignment());
    socket.receive(assignment());
    assert.ok(client.closed);
    await delay(5);
    assert.deepEqual(socket.sent, []);
});

test('gap, duplicate and malformed simulation messages are rejected without an ACK', async t => {
    for (const invalid of [packet(2), packet(0), new ArrayBuffer(93)]) {
        const { socket, client, sequences } = makeClient(t);
        await enterStreaming(socket);
        socket.receive(packet(0));
        await waitFor(() => socket.sent.length === 2, 'first ACK');
        socket.receive(invalid);
        await waitFor(() => client.closed, 'packet rejection');
        assert.deepEqual(sequences, [0]);
        assert.equal(socket.sent.length, 2);
    }
});

test('closing during initialization or GPU work prevents a late READY or ACK', async t => {
    const init = deferred();
    const first = makeClient(t, { onAssignment: () => init.promise });
    first.socket.receive(assignment());
    first.client.close();
    init.resolve();
    await delay(5);
    assert.deepEqual(first.socket.sent, []);
    const fence = deferred();
    const second = makeClient(t, { onPacket: () => fence.promise });
    await enterStreaming(second.socket);
    second.socket.receive(packet(0));
    second.client.close('GPU device lost');
    fence.resolve();
    await delay(5);
    assert.equal(second.socket.sent.length, 1);
    assert.deepEqual(second.closed, ['GPU device lost']);
});

test('decoder uses existing pipeline entry points and gates ACK on GPU fence and error scopes', async t => {
    const gpu = makeGpu();
    const gate = deferred();
    let state;
    const { socket, client, closed } = makeClient(t, {
        onAssignment: async value => { state = await createNetworkDecoder(gpu.device, value.slotCapacity, 'mock shader'); },
        onPacket: value => decodeNetworkPacket(gpu.device, state, value),
    });
    await enterStreaming(socket);
    assert.deepEqual(gpu.pipelines, ['copyNextToPrevious', 'applyUpdates', 'applyNewBoids']);
    assert.deepEqual(gpu.scopes, []);
    gpu.setFence(gate.promise);
    socket.receive(packet(0));
    assert.equal(gpu.submissions(), 1);
    assert.equal(socket.sent.length, 1);
    gate.resolve();
    await waitFor(() => socket.sent.length === 2, 'GPU completion ACK');
    assert.deepEqual(gpu.scopes, []);
    gpu.setFailure({ message: 'test validation failure' });
    socket.receive(packet(1));
    await waitFor(() => client.closed, 'GPU error closure');
    assert.match(closed[0], /test validation failure/);
    assert.equal(socket.sent.length, 2);
    assert.deepEqual(gpu.scopes, []);
});

test('initialization rejection and rejected queue fence fail closed', async t => {
    const gpu = makeGpu();
    gpu.setShaderErrors([{ type: 'error', message: 'test shader failure' }]);
    const first = makeClient(t, { onAssignment: async value => { await createNetworkDecoder(gpu.device, value.slotCapacity, 'mock shader'); } });
    first.socket.receive(assignment());
    await waitFor(() => first.client.closed, 'shader failure');
    assert.match(first.closed[0], /test shader failure/);
    assert.deepEqual(first.socket.sent, []);
    assert.deepEqual(gpu.scopes, []);
    const other = makeGpu();
    let state;
    const second = makeClient(t, {
        onAssignment: async value => { state = await createNetworkDecoder(other.device, value.slotCapacity, 'mock shader'); },
        onPacket: value => decodeNetworkPacket(other.device, state, value),
    });
    await enterStreaming(second.socket);
    const fence = deferred();
    other.setFence(fence.promise);
    second.socket.receive(packet(0));
    fence.reject(new Error('test queue failure'));
    await waitFor(() => second.client.closed, 'queue failure');
    assert.match(second.closed[0], /test queue failure/);
    assert.equal(second.socket.sent.length, 1);
    assert.deepEqual(other.scopes, []);
});

async function startHost(t, count) {
    const executable = resolve(process.env.NETWORK_HOST_TEST_SERVER ?? (process.platform === 'win32'
        ? '.host-test/build/Release/networkHostTestServer.exe' : '.host-test/build/networkHostTestServer'));
    const child = spawn(executable, ['0', String(count), 'normal'], { windowsHide: true });
    let output = '';
    let errors = '';
    let failure;
    child.stdout.on('data', data => { output += data; });
    child.stderr.on('data', data => { errors += data; });
    child.on('error', error => { failure = error; });
    const exited = new Promise(done => child.once('close', done));
    t.after(async () => {
        if (child.exitCode === null && child.signalCode === null) child.kill('SIGTERM');
        await exited;
    });
    await waitFor(() => {
        if (failure) throw failure;
        if (child.exitCode !== null) throw new Error(`Server exited: ${output}\n${errors}`);
        return /Listening on 127\.0\.0\.1:(\d+)/.test(output);
    }, 'host listener');
    return { port: Number(output.match(/Listening on 127\.0\.0\.1:(\d+)/)[1]), errors: () => errors };
}

function connectToHost(t, port, hold = false) {
    const gpu = makeGpu();
    const gate = deferred();
    const result = { sequences: [], reasons: [] };
    let state;
    const client = new NetworkClient(`ws://127.0.0.1:${port}`, {
        onAssignment: async value => {
            result.assignment = value;
            state = await createNetworkDecoder(gpu.device, value.slotCapacity, 'mock shader');
        },
        onStarted: () => {},
        onPacket: async value => {
            const sequence = value.update.header.sequence;
            if (hold) gpu.setFence(gate.promise);
            await decodeNetworkPacket(gpu.device, state, value);
            result.sequences.push(sequence);
        },
        onClosed: reason => result.reasons.push(reason),
    });
    t.after(() => { client.close(); gate.resolve(); });
    return { client, result, gpu, gate };
}

test('actual N5 C++ host streams through two production receivers and decoder-control paths', { timeout: 30000 }, async t => {
    const host = await startHost(t, 2);
    const clients = [connectToHost(t, host.port), connectToHost(t, host.port)];
    await waitFor(() => clients.every(c => c.result.sequences.length >= 12), '12 packets per client');
    assert.deepEqual(clients.map(c => c.result.assignment.cameraIndex).sort(), [0, 1]);
    for (const { client, result, gpu } of clients) {
        assert.deepEqual(result.sequences.slice(0, 12), Array.from({ length: 12 }, (_, i) => i));
        assert.ok(!client.closed);
        assert.ok(gpu.submissions() >= 12);
    }
    assert.equal(host.errors(), '');
});

test('actual host isolates a receiver whose GPU completion is stalled', { timeout: 30000 }, async t => {
    const host = await startHost(t, 2);
    const slow = connectToHost(t, host.port, true);
    const healthy = connectToHost(t, host.port);
    await waitFor(() => slow.client.closed, 'slow receiver closure');
    assert.match(host.errors(), /unacknowledged packet limit reached/);
    await waitFor(() => healthy.result.sequences.length >= 12, 'healthy receiver continuation');
    assert.ok(!healthy.client.closed);
    assert.equal(slow.gpu.submissions(), 1);
    slow.gate.resolve();
});
