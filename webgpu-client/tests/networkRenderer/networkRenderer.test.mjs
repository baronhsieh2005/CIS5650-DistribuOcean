import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const compiled = name => resolve('.render-test/client', name);
const shadersPath = require.resolve(compiled('shaders/shaders.js'));
require.cache[shadersPath] = {
    id: shadersPath, filename: shadersPath, loaded: true,
    exports: {
        // This recording mock checks resource ownership and descriptors, not WGSL execution.
        // Browser probes import and compile the actual composed production modules.
        boidRenderSrc: 'controlled local shader',
        networkBoidRenderSrc: 'controlled network shader',
    },
};
const { NetworkRenderer } = require(compiled('renderers/networkRenderer.js'));
const { BoidRenderer } = require(compiled('renderers/boidRenderer.js'));
const { NetworkBoidRenderer } = require(compiled('renderers/networkBoidRenderer.js'));
const { createNetworkBoidProxy, NETWORK_BOID_PROXY_INDEX_COUNT, NETWORK_BOID_PROXY_VERTEX_COUNT,
    NETWORK_BOID_VERTEX_STRIDE } = require(compiled('renderers/networkBoidGeometry.js'));

globalThis.GPUTextureUsage = { RENDER_ATTACHMENT: 16 };
globalThis.GPUBufferUsage = { UNIFORM: 16, COPY_DST: 8, VERTEX: 2, INDEX: 32 };

function deferred() {
    let resolve, reject;
    const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
    return { promise, resolve, reject };
}

function mockFrames() {
    let id = 0;
    const pending = new Map();
    globalThis.requestAnimationFrame = callback => { pending.set(++id, callback); return id; };
    globalThis.cancelAnimationFrame = key => pending.delete(key);
    return {
        pending,
        tick(time) {
            const callbacks = [...pending.values()];
            pending.clear();
            for (const callback of callbacks) callback(time);
        },
    };
}

function makeRenderer() {
    const events = [];
    const fences = [];
    const failures = [];
    const textures = [];
    const buffers = [];
    const canvas = { width: 1, height: 1, clientWidth: 320, clientHeight: 240 };
    globalThis.window = { devicePixelRatio: 3 };
    const camera = {
        layout: {}, bindGroup: {},
        viewport(width, height) {
            const viewportWidth = Math.min(width, height * 2);
            const viewportHeight = Math.min(height, width / 2);
            return { x: (width - viewportWidth) / 2, y: (height - viewportHeight) / 2,
                width: viewportWidth, height: viewportHeight };
        },
    };
    const buffer = {};
    const interpolation = { layout: {}, bindGroup: {},
        update(time) { events.push(['interpolate', time]); },
        destroy() { events.push(['interpolationDestroy']); } };
    let stageDisposed = false;
    const stage = { camera, boids: { nextState: buffer }, interpolation, slotCapacity: 257, drawCount: 17, renderable: false,
        get presentation() { return this.renderable ? { bank: 0, sequence: 0, drawBound: this.drawCount,
            boids: this.boids, camera: this.camera, interpolationBindGroup: this.interpolation.bindGroup,
            timing: { completionTime: 0, interval: 0 } } : undefined; },
        dispose() { if (stageDisposed) return; stageDisposed = true; this.renderable = false; this.interpolation.destroy(); },
        get drawState() { return { status: this.renderable ? (this.drawCount ? 'ready' : 'empty') : 'decoding',
            drawBound: this.drawCount, slotCapacity: this.slotCapacity, completedSequence: 0 }; } };
    const context = { getCurrentTexture() { return { createView: () => ({}) }; } };
    const pass = {
        setViewport(...args) { events.push(['viewport', ...args]); },
        setPipeline(pipeline) { events.push(['pipeline', pipeline]); },
        setBindGroup(...args) { events.push(['bind', ...args]); },
        setVertexBuffer(...args) { events.push(['vertex', ...args]); },
        setIndexBuffer(...args) { events.push(['index', ...args]); },
        draw(...args) { events.push(['draw', ...args]); },
        drawIndexed(...args) { events.push(['drawIndexed', ...args]); },
        end() { events.push(['end']); },
    };
    const device = {
        limits: { maxTextureDimension2D: 1024 },
        createShaderModule(descriptor) { return descriptor; },
        createBuffer(descriptor) {
            const buffer = { descriptor, destroyed: false, destroyCalls: 0,
                destroy() { this.destroyed = true; ++this.destroyCalls; } };
            buffers.push(buffer);
            return buffer;
        },
        createBindGroup(descriptor) { return descriptor; },
        createPipelineLayout(descriptor) { return descriptor; },
        createRenderPipeline(descriptor) { events.push(['createPipeline', descriptor]); return descriptor; },
        createTexture(descriptor) {
            const texture = { descriptor, destroyed: false, createView: () => ({}), destroy() { this.destroyed = true; } };
            textures.push(texture);
            return texture;
        },
        createCommandEncoder() {
            return { beginRenderPass(descriptor) { events.push(['pass', descriptor]); return pass; }, finish() { return {}; } };
        },
        queue: {
            writeBuffer(buffer, offset, data) { events.push(['write', buffer, offset, Array.from(data)]); },
            submit(commands) { events.push(['submit', commands]); },
            onSubmittedWorkDone() { const fence = deferred(); fences.push(fence); return fence.promise; },
        },
    };
    const rate = { textContent: '' };
    const frames = mockFrames();
    const renderer = new NetworkRenderer(device, context, canvas, 'rgba8unorm', stage, rate, error => failures.push(error));
    const count = name => events.filter(event => event[0] === name).length;
    return { renderer, events, fences, failures, textures, buffers, canvas, camera, buffer, stage, device, context, pass, rate, frames, count };
}

test('network pipeline keeps the decoded instance layout and fitted viewport with interpolation bindings', () => {
    const r = makeRenderer();
    const descriptor = r.events.find(event => event[0] === 'createPipeline')[1];
    assert.deepEqual(descriptor.layout.bindGroupLayouts, [r.camera.layout, r.stage.interpolation.layout]);
    assert.equal(descriptor.vertex.entryPoint, 'networkVertex');
    assert.deepEqual(descriptor.vertex.buffers[0], { arrayStride: 32, stepMode: 'instance', attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x4' },
        { shaderLocation: 1, offset: 16, format: 'float32x4' },
    ] });
    assert.deepEqual(descriptor.vertex.buffers[1], { arrayStride: 24, stepMode: 'vertex', attributes: [
        { shaderLocation: 2, offset: 0, format: 'float32x3' },
        { shaderLocation: 3, offset: 12, format: 'float32x3' },
    ] });
    assert.equal(descriptor.depthStencil.depthCompare, 'less');
    r.stage.renderable = true;
    r.renderer.start();
    r.frames.tick(0);
    assert.deepEqual(r.events.find(event => event[0] === 'viewport'), ['viewport', 0, 80, 640, 320, 0, 1]);
    assert.deepEqual(r.events.find(event => event[0] === 'vertex'), ['vertex', 0, r.buffer]);
    assert.deepEqual(r.events.filter(event => event[0] === 'bind'), [
        ['bind', 0, r.camera.bindGroup], ['bind', 1, r.stage.interpolation.bindGroup],
    ]);
    assert.deepEqual(r.events.find(event => event[0] === 'drawIndexed'), ['drawIndexed', NETWORK_BOID_PROXY_INDEX_COUNT, 17]);
    assert.equal(r.events.find(event => event[0] === 'index')[2], 'uint16');
    assert.equal(r.count('draw'), 0);
    assert.equal(r.count('submit'), 1);
    r.renderer.dispose();
});

test('shared indexed geometry uploads once and survives repeated draws before one disposal', async () => {
    const r = makeRenderer();
    const vertices = r.buffers.find(buffer => buffer.descriptor.label === 'network shared boid vertices');
    const indices = r.buffers.find(buffer => buffer.descriptor.label === 'network shared boid indices');
    assert.equal(vertices.descriptor.size, NETWORK_BOID_PROXY_VERTEX_COUNT * NETWORK_BOID_VERTEX_STRIDE);
    assert.equal(indices.descriptor.size, NETWORK_BOID_PROXY_INDEX_COUNT * 2);
    assert.equal(vertices.descriptor.usage, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    assert.equal(indices.descriptor.usage, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);
    assert.equal(r.count('write'), 2);
    r.stage.renderable = true;
    r.renderer.start();
    for (const time of [0, 16, 32]) {
        r.frames.tick(time);
        r.fences.at(-1).resolve(); await r.fences.at(-1).promise;
    }
    assert.equal(r.count('createPipeline'), 1);
    assert.equal(r.buffers.length, 2);
    assert.equal(r.count('write'), 2);
    assert.deepEqual(r.events.filter(event => event[0] === 'vertex' && event[1] === 1),
        Array.from({ length: 3 }, () => ['vertex', 1, vertices]));
    assert.deepEqual(r.events.filter(event => event[0] === 'index'),
        Array.from({ length: 3 }, () => ['index', indices, 'uint16']));
    r.renderer.dispose(); r.renderer.dispose();
    assert.equal(vertices.destroyCalls, 1);
    assert.equal(indices.destroyCalls, 1);
});

test('indexed mesh input supports uint16 padding and uint32 indices without changing instance count', () => {
    const r = makeRenderer();
    const vertices = new Float32Array([
        0, 0, 1, 0, 1, 0,
        -1, 0, -1, 0, 1, 0,
        1, 0, -1, 0, 1, 0,
    ]);
    for (const [Indices, format, size] of [[Uint16Array, 'uint16', 8], [Uint32Array, 'uint32', 12]]) {
        const start = r.events.length;
        const mesh = new NetworkBoidRenderer(r.device, r.context, r.canvas, r.camera, 'rgba8unorm',
            r.stage.interpolation, { vertices, indices: new Indices([0, 1, 2]) });
        const index = r.buffers.at(-1);
        assert.equal(index.descriptor.size, size);
        const uploaded = r.events.slice(start).filter(event => event[0] === 'write').at(-1);
        assert.deepEqual(uploaded[3], format === 'uint16' ? [0, 1, 2, 0] : [0, 1, 2]);
        mesh.drawBoids(r.pass, r.buffer, 7);
        assert.deepEqual(r.events.slice(start).find(event => event[0] === 'index'), ['index', index, format]);
        assert.deepEqual(r.events.slice(start).find(event => event[0] === 'drawIndexed'), ['drawIndexed', 3, 7]);
        mesh.destroy(); mesh.destroy();
        assert.equal(index.destroyCalls, 1);
        assert.throws(() => mesh.drawBoids(r.pass, r.buffer, 7), /destroyed/);
    }
    r.renderer.dispose();
});

test('mesh construction releases partially allocated buffers and rejects invalid topology before allocation', () => {
    for (const failure of ['index allocation', 'vertex upload', 'index upload']) {
        const r = makeRenderer();
        const existing = r.buffers.length;
        const allocate = r.device.createBuffer;
        const upload = r.device.queue.writeBuffer;
        r.device.createBuffer = descriptor => {
            if (failure === 'index allocation' && descriptor.label === 'network shared boid indices') throw new Error(failure);
            return allocate(descriptor);
        };
        r.device.queue.writeBuffer = (buffer, ...args) => {
            if (failure === 'vertex upload' && buffer.descriptor.label === 'network shared boid vertices' ||
                failure === 'index upload' && buffer.descriptor.label === 'network shared boid indices') throw new Error(failure);
            return upload(buffer, ...args);
        };
        assert.throws(() => new NetworkBoidRenderer(r.device, r.context, r.canvas, r.camera, 'rgba8unorm',
            r.stage.interpolation), new RegExp(failure));
        assert.ok(r.buffers.length > existing);
        assert.ok(r.buffers.slice(existing).every(buffer => buffer.destroyCalls === 1));
        r.renderer.dispose();
    }
    const r = makeRenderer();
    const before = r.buffers.length;
    for (const geometry of [
        { vertices: new Float32Array(), indices: new Uint16Array([0, 1, 2]) },
        { vertices: new Float32Array(18), indices: new Uint16Array([0, 1]) },
        { vertices: new Float32Array(18), indices: new Uint16Array([0, 1, 3]) },
    ]) assert.throws(() => new NetworkBoidRenderer(r.device, r.context, r.canvas, r.camera, 'rgba8unorm',
        r.stage.interpolation, geometry), RangeError);
    assert.equal(r.buffers.length, before);
    r.renderer.dispose();
});

test('proxy is a closed local +Z-nose mesh with unit outward flat normals', () => {
    const { vertices, indices } = createNetworkBoidProxy();
    assert.equal(vertices.length * 4, NETWORK_BOID_PROXY_VERTEX_COUNT * NETWORK_BOID_VERTEX_STRIDE);
    assert.equal(indices.length, NETWORK_BOID_PROXY_INDEX_COUNT);
    const positions = Array.from({ length: vertices.length / 6 }, (_, index) => Array.from(vertices.slice(index * 6, index * 6 + 3)));
    const corners = [...new Map(positions.map(position => [position.join(','), position])).values()];
    assert.equal(corners.length, 4);
    assert.deepEqual(corners.reduce((nose, point) => point[2] > nose[2] ? point : nose), [0, 0, Math.fround(1.6)]);
    const center = [0, 1, 2].map(axis => corners.reduce((sum, point) => sum + point[axis], 0) / 4);
    const edges = new Map();
    for (let offset = 0; offset < indices.length; offset += 3) {
        const face = Array.from(indices.slice(offset, offset + 3));
        const points = face.map(index => positions[index]);
        const normal = Array.from(vertices.slice(face[0] * 6 + 3, face[0] * 6 + 6));
        assert.ok(Math.abs(Math.hypot(...normal) - 1) < 1e-6);
        for (const index of face) assert.deepEqual(Array.from(vertices.slice(index * 6 + 3, index * 6 + 6)), normal);
        const centroid = [0, 1, 2].map(axis => points.reduce((sum, point) => sum + point[axis], 0) / 3);
        assert.ok(normal.reduce((sum, value, axis) => sum + value * (centroid[axis] - center[axis]), 0) > 0);
        for (let i = 0; i < 3; ++i) {
            const endpoints = [points[i].join(','), points[(i + 1) % 3].join(',')].sort();
            const key = endpoints.join('|');
            edges.set(key, (edges.get(key) ?? 0) + 1);
        }
    }
    assert.equal(edges.size, 6);
    assert.ok([...edges.values()].every(count => count === 2));
});

test('no render before a completed publication, no overlapping canvas submissions, and no render for terminal state', async () => {
    const r = makeRenderer();
    r.renderer.start();
    r.frames.tick(0);
    assert.equal(r.count('submit'), 0);
    r.stage.renderable = true;
    r.frames.tick(16);
    r.frames.tick(32);
    assert.equal(r.count('submit'), 1);
    assert.equal(r.fences.length, 1);
    r.fences[0].resolve();
    await r.fences[0].promise;
    r.stage.renderable = false;
    r.frames.tick(48);
    assert.equal(r.count('submit'), 1);
    r.stage.renderable = true;
    r.frames.tick(64);
    assert.equal(r.count('submit'), 2);
    r.frames.tick(600);
    assert.match(r.rate.textContent, /FPS \(submitted\)/);
    r.renderer.dispose();
});

test('canvas limits, zero-size skip and depth texture replacement', async () => {
    const r = makeRenderer();
    r.stage.renderable = true;
    r.canvas.clientWidth = 0;
    r.renderer.start();
    r.frames.tick(0);
    assert.equal(r.count('submit'), 0);
    r.canvas.clientWidth = 320;
    r.frames.tick(16);
    assert.deepEqual(r.textures[0].descriptor.size, [640, 480]);
    r.fences[0].resolve(); await r.fences[0].promise;
    r.frames.tick(32);
    assert.equal(r.textures.length, 1);
    r.fences[1].resolve(); await r.fences[1].promise;
    r.canvas.clientWidth = 1200;
    r.canvas.clientHeight = 600;
    r.frames.tick(48);
    assert.deepEqual(r.textures[1].descriptor.size, [1024, 512]);
    assert.equal(r.textures[0].destroyed, true);
    r.renderer.dispose();
    assert.equal(r.textures[1].destroyed, true);
});

test('dispose cancels the loop and ignores a late render-fence rejection', async () => {
    const r = makeRenderer();
    r.stage.renderable = true;
    r.renderer.start(); r.frames.tick(0);
    r.renderer.dispose(); r.renderer.dispose();
    assert.equal(r.frames.pending.size, 0);
    assert.equal(r.textures[0].destroyed, true);
    r.fences[0].reject(new Error('device destroyed'));
    await Promise.resolve();
    assert.deepEqual(r.failures, []);
    assert.equal(r.count('interpolationDestroy'), 1);
});

test('synchronous draw failure and asynchronous completion failure stop the loop and report once', async () => {
    const sync = makeRenderer();
    sync.stage.renderable = true;
    sync.device.queue.submit = () => { throw new Error('submit failed'); };
    sync.renderer.start(); sync.frames.tick(0);
    assert.equal(sync.frames.pending.size, 0);
    assert.equal(sync.failures[0].message, 'submit failed');
    assert.equal(sync.textures[0].destroyed, true);
    const async = makeRenderer();
    async.stage.renderable = true;
    async.renderer.start(); async.frames.tick(0);
    async.fences[0].reject(new Error('completion failed'));
    await Promise.resolve();
    assert.equal(async.frames.pending.size, 0);
    assert.equal(async.failures[0].message, 'completion failed');
    assert.equal(async.textures[0].destroyed, true);
});

test('local renderer can still draw without setting a fitted viewport', () => {
    const r = makeRenderer();
    const local = new BoidRenderer(r.device, r.context, r.canvas, r.camera, 'rgba8unorm');
    local.draw(r.device.createCommandEncoder(), r.buffer, 17);
    assert.equal(r.count('viewport'), 0);
    assert.deepEqual(r.events.find(event => event[0] === 'draw'), ['draw', 3, 17]);
    const pipeline = r.events.filter(event => event[0] === 'createPipeline').at(-1)[1];
    assert.deepEqual(pipeline.layout.bindGroupLayouts, [r.camera.layout]);
    assert.equal(pipeline.vertex.entryPoint, 'vertex');
    assert.deepEqual(r.events.filter(event => event[0] === 'bind'), [['bind', 0, r.camera.bindGroup]]);
    local.destroy();
    r.renderer.dispose();
});

test('actual stage makes decoded state renderable only after successful GPU completion', async () => {
    const cameraPath = require.resolve(compiled('stage/networkCamera.js'));
    class Camera {
        update() {}
        destroy() {}
    }
    require.cache[cameraPath] = { id: cameraPath, filename: cameraPath, loaded: true, exports: { NetworkCamera: Camera } };
    const { NetworkStage } = require(compiled('stage/networkStage.js'));
    globalThis.GPUBufferUsage = { STORAGE: 1, VERTEX: 2, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 16, INDEX: 32 };
    globalThis.GPUShaderStage = { COMPUTE: 1, VERTEX: 2 };
    let fence = deferred();
    const device = {
        lost: new Promise(() => {}),
        createBuffer: descriptor => ({ ...descriptor, destroy() {} }),
        createBindGroupLayout: descriptor => descriptor,
        createPipelineLayout: descriptor => descriptor,
        createBindGroup: descriptor => descriptor,
        createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
        createComputePipelineAsync: async descriptor => descriptor,
        pushErrorScope() {}, async popErrorScope() { return null; },
        createCommandEncoder() {
            return { beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
                copyBufferToBuffer() {}, finish: () => ({}) };
        },
        queue: { writeBuffer() {}, submit() {}, onSubmittedWorkDone: () => fence.promise },
    };
    const stage = await NetworkStage.create(device, 4, 'mock shader');
    const camera = { position: [0, 0, 0], inverseProjView: new Float32Array(16), maxDepth: 1 };
    const packet = sequence => ({ update: { header: { sequence, byteLength: 0 }, bytes: new Uint8Array() },
        newBoids: { header: { sequence, byteLength: 0, camera }, bytes: new Uint8Array() } });
    assert.equal(stage.renderable, false);
    const first = stage.decode(packet(0));
    assert.equal(stage.renderable, false);
    fence.resolve(); await first;
    assert.equal(stage.renderable, true);
    fence = deferred();
    const second = stage.decode(packet(1));
    assert.equal(stage.renderable, true);
    fence.reject(new Error('decode failed'));
    await assert.rejects(second, /decode failed/);
    assert.equal(stage.renderable, false);
});


test('XR draws share one prepared factor while binding each current view camera and the network group', () => {
    const r = makeRenderer();
    const identity = () => new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
    const left = { projectionMatrix: identity(), transform: { matrix: identity(), inverse: { matrix: identity() } } };
    const right = { projectionMatrix: identity(), transform: { matrix: identity(), inverse: { matrix: identity() } } };
    right.transform.inverse.matrix[12] = 2;
    r.renderer.prepareFrame(100);
    assert.equal(r.count('interpolate'), 0);
    assert.equal(r.renderer.drawXR(r.pass, left, 0), false);
    r.stage.renderable = true;
    r.renderer.prepareFrame(123);
    assert.equal(r.renderer.drawXR(r.pass, left, 0), true);
    assert.equal(r.renderer.drawXR(r.pass, right, 1), true);
    assert.deepEqual(r.events.filter(event => event[0] === 'interpolate'), [['interpolate', 123]]);
    const cameraGroups = r.events.filter(event => event[0] === 'bind' && event[1] === 0).map(event => event[2]);
    assert.equal(cameraGroups.length, 2);
    assert.notEqual(cameraGroups[0], r.camera.bindGroup);
    assert.notEqual(cameraGroups[0], cameraGroups[1]);
    assert.deepEqual(r.events.filter(event => event[0] === 'bind' && event[1] === 1), [
        ['bind', 1, r.stage.interpolation.bindGroup], ['bind', 1, r.stage.interpolation.bindGroup],
    ]);
    const uniforms = r.events.filter(event => event[0] === 'write' && event[1].descriptor.label === 'XR camera uniforms');
    assert.equal(uniforms.length, 2);
    assert.equal(uniforms[0][3][12], 0);
    assert.equal(uniforms[1][3][12], 2);
    assert.ok(Math.abs(uniforms[0][3][0] - 0.1) < 1e-7);
    assert.equal(r.count('drawIndexed'), 2);
    assert.deepEqual(r.events.filter(event => event[0] === 'drawIndexed'), [
        ['drawIndexed', NETWORK_BOID_PROXY_INDEX_COUNT, 17], ['drawIndexed', NETWORK_BOID_PROXY_INDEX_COUNT, 17],
    ]);
    assert.equal(r.count('submit'), 0);
    r.stage.renderable = false;
    r.renderer.prepareFrame(150);
    assert.equal(r.renderer.drawXR(r.pass, left, 0), false);
    assert.equal(r.count('interpolate'), 1);
    r.renderer.dispose();
    r.renderer.dispose();
    r.stage.renderable = true;
    r.renderer.prepareFrame(200);
    assert.equal(r.renderer.drawXR(r.pass, left, 0), false);
    assert.equal(r.count('interpolate'), 1);
    assert.equal(r.count('interpolationDestroy'), 1);
    assert.equal(r.buffers.every(buffer => buffer.destroyed), true);
});

test('an empty completed prefix clears the canvas and does not report a boid-bearing XR view', () => {
    const r = makeRenderer();
    r.stage.renderable = true;
    r.stage.drawCount = 0;
    assert.deepEqual(r.renderer.prepareFrame(100), { status: 'empty', drawBound: 0, slotCapacity: 257, completedSequence: 0 });
    // No view uniforms should be read or uploaded when there are no requested instances.
    assert.equal(r.renderer.drawXR(r.pass, {}, 0), false);
    assert.equal(r.events.filter(event => event[0] === 'write' && event[1].descriptor.label === 'XR camera uniforms').length, 0);
    assert.equal(r.count('drawIndexed'), 0);
    r.renderer.start();
    r.frames.tick(110);
    assert.equal(r.count('pass'), 1);
    assert.equal(r.count('submit'), 1);
    assert.deepEqual(r.events.find(event => event[0] === 'drawIndexed'), ['drawIndexed', NETWORK_BOID_PROXY_INDEX_COUNT, 0]);
    const snapshot = r.renderer.prepareFrame(120);
    r.stage.drawCount = 9;
    assert.equal(snapshot.drawBound, 0);
    r.renderer.dispose();
    assert.equal(r.renderer.prepareFrame(130).status, 'disposed');
});
