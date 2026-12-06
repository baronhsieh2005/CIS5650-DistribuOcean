import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const compiled = name => resolve('.render-test/client', name);
const shadersPath = require.resolve(compiled('shaders/shaders.js'));
require.cache[shadersPath] = {
    id: shadersPath, filename: shadersPath, loaded: true,
    exports: {
        boidRenderSrc: readFileSync(new URL('../../src/shaders/boids_render.wgsl', import.meta.url), 'utf8'),
        networkBoidRenderSrc: readFileSync(new URL('../../src/shaders/boids_render.wgsl', import.meta.url), 'utf8') +
            readFileSync(new URL('../../src/shaders/network_interpolation.wgsl', import.meta.url), 'utf8'),
    },
};
const { NetworkRenderer } = require(compiled('renderers/networkRenderer.js'));
const { BoidRenderer } = require(compiled('renderers/boidRenderer.js'));

globalThis.GPUTextureUsage = { RENDER_ATTACHMENT: 16 };
globalThis.GPUBufferUsage = { UNIFORM: 16, COPY_DST: 8 };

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
        draw(...args) { events.push(['draw', ...args]); },
        end() { events.push(['end']); },
    };
    const device = {
        limits: { maxTextureDimension2D: 1024 },
        createShaderModule(descriptor) { return descriptor; },
        createBuffer(descriptor) {
            const buffer = { descriptor, destroyed: false, destroy() { this.destroyed = true; } };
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
    assert.deepEqual(descriptor.vertex.buffers, [{ arrayStride: 32, stepMode: 'instance', attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x4' },
        { shaderLocation: 1, offset: 16, format: 'float32x4' },
    ] }]);
    assert.equal(descriptor.depthStencil.depthCompare, 'less');
    r.stage.renderable = true;
    r.renderer.start();
    r.frames.tick(0);
    assert.deepEqual(r.events.find(event => event[0] === 'viewport'), ['viewport', 0, 80, 640, 320, 0, 1]);
    assert.deepEqual(r.events.find(event => event[0] === 'vertex'), ['vertex', 0, r.buffer]);
    assert.deepEqual(r.events.filter(event => event[0] === 'bind'), [
        ['bind', 0, r.camera.bindGroup], ['bind', 1, r.stage.interpolation.bindGroup],
    ]);
    assert.deepEqual(r.events.find(event => event[0] === 'draw'), ['draw', 3, 17]);
    assert.equal(r.count('submit'), 1);
    r.renderer.dispose();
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
    globalThis.GPUBufferUsage = { STORAGE: 1, VERTEX: 2, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 16 };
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
    const uniforms = r.events.filter(event => event[0] === 'write');
    assert.equal(uniforms.length, 2);
    assert.equal(uniforms[0][3][12], 0);
    assert.equal(uniforms[1][3][12], 2);
    assert.ok(Math.abs(uniforms[0][3][0] - 0.1) < 1e-7);
    assert.equal(r.count('draw'), 2);
    assert.deepEqual(r.events.filter(event => event[0] === 'draw'), [['draw', 3, 17], ['draw', 3, 17]]);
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
    assert.equal(r.count('write'), 0);
    assert.equal(r.count('draw'), 0);
    r.renderer.start();
    r.frames.tick(110);
    assert.equal(r.count('pass'), 1);
    assert.equal(r.count('submit'), 1);
    assert.deepEqual(r.events.find(event => event[0] === 'draw'), ['draw', 3, 0]);
    const snapshot = r.renderer.prepareFrame(120);
    r.stage.drawCount = 9;
    assert.equal(snapshot.drawBound, 0);
    r.renderer.dispose();
    assert.equal(r.renderer.prepareFrame(130).status, 'disposed');
});
