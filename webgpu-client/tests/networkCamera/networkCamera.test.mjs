import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const { reconstructNetworkCamera, fitCameraViewport } = require(resolve('.camera-test/client/stage/networkCameraMath.js'));
const { NetworkCamera } = require(resolve('.camera-test/client/stage/networkCamera.js'));
const { receiveNetworkMessage } = require(resolve('.camera-test/client/network/packetWire.js'));
const { setNetworkPacketCallback } = require(resolve('.camera-test/client/network/cudaPacket.js'));
const fixtures = JSON.parse(readFileSync(new URL('./cameraFixtures.json', import.meta.url), 'utf8'));

function packetCamera(fixture) {
    let camera;
    setNetworkPacketCallback(packet => { camera = packet.newBoids.header.camera; });
    receiveNetworkMessage(Uint8Array.from(Buffer.from(fixture.wire, 'hex')).buffer, 20000);
    assert.ok(camera);
    return camera;
}

function close(actual, expected, tolerance = 0.002) {
    assert.ok(Number.isFinite(actual) && Math.abs(actual - expected) <= tolerance,
        `${actual} differs from ${expected} by more than ${tolerance}`);
}

function project(matrix, point) {
    const clip = [0, 1, 2, 3].map(row => matrix[row] * point[0] + matrix[4 + row] * point[1] +
        matrix[8 + row] * point[2] + matrix[12 + row]);
    return clip.slice(0, 3).map(value => value / clip[3]);
}

test('100 host-generated wire headers preserve perspective, basis and OpenGL-to-WebGPU projection', () => {
    assert.equal(fixtures.length, 100);
    let maxAspectError = 0;
    let maxBasisError = 0;
    let maxNdcError = 0;
    for (const fixture of fixtures) {
        const camera = packetCamera(fixture);
        const original = camera.inverseProjView.slice();
        const result = reconstructNetworkCamera(camera);
        assert.deepEqual(camera.inverseProjView, original);
        close(result.aspectRatio, fixture.aspect, 0.0005);
        maxAspectError = Math.max(maxAspectError, Math.abs(result.aspectRatio - fixture.aspect));
        for (const key of ['right', 'up']) {
            close(Math.hypot(...result[key]), 1, 1e-12);
            result[key].forEach((value, i) => {
                close(value, fixture[key][i], 0.0005);
                maxBasisError = Math.max(maxBasisError, Math.abs(value - fixture[key][i]));
            });
        }
        for (const distance of [0.1, 0.15, 1, 10, 100, 500, 1000]) {
            for (const [x, y] of [[0, 0], [0.3, -0.2], [-0.3, 0.2]]) {
                const point = camera.position.map((value, i) => value + distance *
                    (fixture.forward[i] + x * fixture.right[i] + y * fixture.up[i]));
                const expected = project(fixture.matrix, point);
                expected[2] = (expected[2] + 1) * 0.5;
                project(result.viewProjection, point).forEach((value, i) => {
                    close(value, expected[i]);
                    maxNdcError = Math.max(maxNdcError, Math.abs(value - expected[i]));
                });
            }
        }
    }
    console.log({ maxAspectError, maxBasisError, maxNdcError });
});

test('near-plane and far-plane depth conventions, horizontal and vertical signs', () => {
    const fixture = fixtures[0];
    const camera = packetCamera(fixture);
    const { viewProjection } = reconstructNetworkCamera(camera);
    const point = (distance, x = 0, y = 0) => camera.position.map((value, i) => value +
        distance * (fixture.forward[i] + x * fixture.right[i] + y * fixture.up[i]));
    close(project(viewProjection, point(0.1))[2], 0);
    close(project(viewProjection, point(1000))[2], 1);
    assert.ok(project(viewProjection, point(0.05))[2] < 0);
    assert.ok(project(viewProjection, point(0.15))[2] > 0);
    assert.ok(project(viewProjection, point(10, 0.2))[0] > 0);
    assert.ok(project(viewProjection, point(10, 0, 0.2))[1] > 0);
});

test('invalid matrix inputs are rejected without modifying metadata', () => {
    const camera = packetCamera(fixtures[0]);
    for (const matrix of [new Float32Array(15), new Float32Array(16),
        new Float32Array(16).fill(NaN), new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1])]) {
        assert.throws(() => reconstructNetworkCamera({ ...camera, inverseProjView: matrix }), RangeError);
    }
});

test('letterbox and pillarbox preserve host aspect without stretching', () => {
    for (const [width, height] of [[1920, 1080], [1080, 1920], [1920, 1200], [3000, 1000], [1, 1]]) {
        const viewport = fitCameraViewport(width, height, 16 / 9);
        close(viewport.width / viewport.height, 16 / 9, 1e-12);
        close(2 * viewport.x + viewport.width, width, 1e-9);
        close(2 * viewport.y + viewport.height, height, 1e-9);
        assert.ok(viewport.width <= width && viewport.height <= height);
        assert.ok(viewport.x === 0 || viewport.y === 0);
    }
    assert.throws(() => fitCameraViewport(0, 100, 1), RangeError);
    assert.throws(() => fitCameraViewport(100, 100, NaN), RangeError);
});

test('camera owns one renderer-compatible uniform buffer and writes complete state on every update', () => {
    globalThis.GPUBufferUsage = { UNIFORM: 64, COPY_DST: 8, COPY_SRC: 4 };
    globalThis.GPUShaderStage = { VERTEX: 1 };
    const writes = [];
    const buffers = [];
    const device = {
        createBuffer(descriptor) { buffers.push(descriptor); return { descriptor }; },
        createBindGroupLayout(descriptor) { return { descriptor }; },
        createBindGroup(descriptor) { return { descriptor }; },
        queue: { writeBuffer(buffer, offset, data) { writes.push({ buffer, offset, data: Array.from(data) }); } },
    };
    const camera = new NetworkCamera(device);
    assert.equal(camera.ready, false);
    assert.throws(() => camera.viewport(100, 100));
    assert.equal(writes.length, 0);
    assert.equal(buffers.length, 1);
    assert.equal(buffers[0].size, 96);
    assert.equal(buffers[0].usage, 76);
    assert.equal(camera.layout.descriptor.entries[0].visibility, 1);
    assert.equal(camera.bindGroup.descriptor.entries[0].resource.buffer, camera.buffer);
    for (const fixture of fixtures.slice(0, 2)) {
        const metadata = packetCamera(fixture);
        const expected = reconstructNetworkCamera(metadata);
        camera.update(metadata);
        const write = writes.at(-1);
        assert.equal(write.buffer, camera.buffer);
        assert.equal(write.offset, 0);
        assert.deepEqual(write.data, Array.from(new Float32Array([...expected.viewProjection, ...expected.right, 0, ...expected.up, 0])));
        close(camera.viewport(1920, 1080).width / camera.viewport(1920, 1080).height, fixture.aspect, 0.0005);
    }
    assert.equal(camera.ready, true);
    assert.equal(writes.length, 2);
    assert.equal(buffers.length, 1);
    assert.throws(() => camera.update({ ...packetCamera(fixtures[0]), inverseProjView: new Float32Array(16) }));
    assert.equal(writes.length, 2);
});

test('camera upload runs inside existing decoder error scopes before compute and completion', async () => {
    const { decodeNetworkPacket } = require(resolve('.camera-test/client/renderers/networkDecoder.js'));
    const events = [];
    const device = {
        pushErrorScope(filter) { events.push(filter); },
        popErrorScope() { events.push('pop'); return Promise.resolve(null); },
        queue: { async onSubmittedWorkDone() { events.push('complete'); } },
    };
    const state = { compute(_packet, beforeCompute) { beforeCompute?.(); events.push('compute'); return 7; } };
    assert.equal(await decodeNetworkPacket(device, state, {}, () => { events.push('camera'); }), 7);
    assert.deepEqual(events, ['internal', 'out-of-memory', 'validation', 'camera', 'compute', 'complete', 'pop', 'pop', 'pop']);
    events.length = 0;
    await assert.rejects(decodeNetworkPacket(device, state, {}, () => { throw new Error('invalid camera'); }), /invalid camera/);
    assert.deepEqual(events, ['internal', 'out-of-memory', 'validation', 'pop', 'pop', 'pop']);
});
