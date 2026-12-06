import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const { NetworkStage } = require(resolve('.framework-test/client/stage/networkStage.js'));
const { OrbitCamera } = require(resolve('.framework-test/client/stage/camera.js'));
const { receiveNetworkMessage } = require(resolve('.framework-test/client/network/packetWire.js'));
const { setNetworkPacketCallback } = require(resolve('.framework-test/client/network/cudaPacket.js'));
const fixtures = JSON.parse(readFileSync(new URL('../networkCamera/cameraFixtures.json', import.meta.url), 'utf8'));

globalThis.GPUBufferUsage = { STORAGE: 1, VERTEX: 2, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 16 };
globalThis.GPUShaderStage = { COMPUTE: 1, VERTEX: 2 };

function makeGpu() {
    const events = [];
    const writes = [];
    const scopes = [];
    const device = {
        lost: new Promise(() => {}),
        limits: { maxTextureDimension2D: 8192 },
        createBuffer(descriptor) { return { ...descriptor, destroy() {} }; },
        createBindGroupLayout(descriptor) { return descriptor; },
        createBindGroup(descriptor) { return descriptor; },
        createPipelineLayout(descriptor) { return descriptor; },
        createShaderModule() { return { getCompilationInfo: async () => ({ messages: [] }) }; },
        async createComputePipelineAsync(descriptor) { events.push(descriptor.compute.entryPoint); return descriptor; },
        pushErrorScope(filter) { scopes.push(filter); },
        async popErrorScope() { assert.ok(scopes.length); scopes.pop(); return null; },
        createCommandEncoder() {
            return { beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; },
                copyBufferToBuffer() {},
                finish() { return {}; } };
        },
        queue: {
            writeBuffer(buffer, offset, data) { events.push(buffer.label); writes.push({ buffer, offset, data }); },
            submit() { events.push('submit'); },
            async onSubmittedWorkDone() { events.push('complete'); },
        },
    };
    return { device, events, writes, scopes };
}

function packetFromFixture(fixture) {
    let packet;
    setNetworkPacketCallback(value => { packet = value; });
    receiveNetworkMessage(Uint8Array.from(Buffer.from(fixture.wire, 'hex')).buffer, 257);
    assert.ok(packet);
    return packet;
}

test('network stage allocates the assigned slot capacity and prepares the same packet camera before decoding', async () => {
    const { device, events, scopes } = makeGpu();
    const stage = await NetworkStage.create(device, 257, 'synthetic shader');
    assert.equal(stage.slotCapacity, 257);
    assert.equal(stage.boids.nextState.size, 257 * 32);
    assert.equal(stage.camera.ready, false);
    assert.deepEqual(events, ['copyNextToPrevious', 'applyUpdates', 'applyNewBoids']);
    assert.equal(scopes.length, 0);
    const packet = packetFromFixture(fixtures[0]);
    events.length = 0;
    await stage.decode(packet);
    assert.equal(stage.camera.ready, true);
    assert.ok(Math.abs(stage.camera.aspectRatio - fixtures[0].aspect) < 0.0005);
    assert.equal(events[0], 'network camera uniforms');
    assert.deepEqual(events.slice(-2), ['submit', 'complete']);
    assert.equal(scopes.length, 0);
});

test('invalid camera prevents stage decoding and queue submission', async () => {
    const { device, events, scopes } = makeGpu();
    const stage = await NetworkStage.create(device, 257, 'synthetic shader');
    const packet = packetFromFixture(fixtures[0]);
    packet.newBoids.header.camera.inverseProjView.fill(0);
    events.length = 0;
    await assert.rejects(stage.decode(packet), RangeError);
    assert.deepEqual(events, []);
    assert.equal(scopes.length, 0);
    assert.equal(stage.camera.ready, false);
});

test('local orbit camera retains its +Z up convention, lens, uniform layout and resize behavior', () => {
    const { device, writes } = makeGpu();
    globalThis.window = { devicePixelRatio: 1, addEventListener() {} };
    const canvas = { width: 1600, height: 900, clientWidth: 1600, clientHeight: 900, addEventListener() {} };
    const camera = new OrbitCamera(device, canvas);
    assert.equal(camera.buffer.size, 96);
    const values = writes.at(-1).data;
    assert.equal(values.length, 24);
    const right = Array.from(values.slice(16, 19));
    const up = Array.from(values.slice(20, 23));
    const close = (actual, expected) => assert.ok(Math.abs(actual - expected) < 0.0001, `${actual} != ${expected}`);
    close(right[0], -Math.sin(0.4));
    close(right[1], Math.cos(0.4));
    close(right[2], 0);
    close(up[0], -Math.sin(0.4) * Math.cos(0.4));
    close(up[1], -Math.sin(0.4) * Math.sin(0.4));
    close(up[2], Math.cos(0.4));
    close(Math.hypot(values[0], values[4], values[8]), Math.sqrt(3) / (1600 / 900));
    close(Math.hypot(values[1], values[5], values[9]), Math.sqrt(3));
    const projectDepth = distance => {
        const eye = [380 * Math.cos(0.4) * Math.cos(0.4), 380 * Math.cos(0.4) * Math.sin(0.4), 380 * Math.sin(0.4)];
        const p = eye.map(value => value * (1 - distance / 380));
        const z = values[2] * p[0] + values[6] * p[1] + values[10] * p[2] + values[14];
        const w = values[3] * p[0] + values[7] * p[1] + values[11] * p[2] + values[15];
        return z / w;
    };
    close(projectDepth(1), (2000 / 1999.9) * 0.9);
    close(projectDepth(2000), 1);
    assert.equal(camera.resize(), false);
    canvas.clientWidth = 900;
    assert.equal(camera.resize(), true);
    assert.equal(canvas.width, 900);
    const resized = writes.at(-1).data;
    close(Math.hypot(resized[0], resized[4], resized[8]), Math.sqrt(3));
});
