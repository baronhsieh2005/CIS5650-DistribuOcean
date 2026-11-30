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
    exports: { boidRenderSrc: readFileSync(new URL('../../src/shaders/boids_render.wgsl', import.meta.url), 'utf8') },
};
const { NetworkRenderer } = require(compiled('renderers/networkRenderer.js'));
const { BoidRenderer } = require(compiled('renderers/boidRenderer.js'));

globalThis.GPUTextureUsage = { RENDER_ATTACHMENT: 16 };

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
    const stage = { camera, boids: { nextState: buffer }, slotCapacity: 257, renderable: false };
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
            submit(commands) { events.push(['submit', commands]); },
            onSubmittedWorkDone() { const fence = deferred(); fences.push(fence); return fence.promise; },
        },
    };
    const rate = { textContent: '' };
    const frames = mockFrames();
    const renderer = new NetworkRenderer(device, context, canvas, 'rgba8unorm', stage, rate, error => failures.push(error));
    const count = name => events.filter(event => event[0] === name).length;
    return { renderer, events, fences, failures, textures, canvas, camera, buffer, stage, device, context, rate, frames, count };
}

test('shared pipeline binds the original decoded instance layout and fitted viewport', () => {
    const r = makeRenderer();
    const descriptor = r.events.find(event => event[0] === 'createPipeline')[1];
    assert.deepEqual(descriptor.layout.bindGroupLayouts, [r.camera.layout]);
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
    assert.deepEqual(r.events.find(event => event[0] === 'bind'), ['bind', 0, r.camera.bindGroup]);
    assert.deepEqual(r.events.find(event => event[0] === 'draw'), ['draw', 3, 257]);
    assert.equal(r.count('submit'), 1);
    r.renderer.dispose();
});

test('no render before a complete decode, no overlapping render submissions, and no render during the next decode', async () => {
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
    local.destroy();
    r.renderer.dispose();
});

test('actual stage makes decoded state renderable only after successful GPU completion', async () => {
    const cameraPath = require.resolve(compiled('stage/networkCamera.js'));
    class Camera {
        update() {}
    }
    require.cache[cameraPath] = { id: cameraPath, filename: cameraPath, loaded: true, exports: { NetworkCamera: Camera } };
    const { NetworkStage } = require(compiled('stage/networkStage.js'));
    globalThis.GPUBufferUsage = { STORAGE: 1, VERTEX: 2, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 16 };
    globalThis.GPUShaderStage = { COMPUTE: 1, VERTEX: 2 };
    let fence = deferred();
    const device = {
        createBuffer: descriptor => descriptor,
        createBindGroupLayout: descriptor => descriptor,
        createPipelineLayout: descriptor => descriptor,
        createBindGroup: descriptor => descriptor,
        createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
        createComputePipelineAsync: async descriptor => descriptor,
        pushErrorScope() {}, async popErrorScope() { return null; },
        createCommandEncoder() {
            return { beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }), finish: () => ({}) };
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
    assert.equal(stage.renderable, false);
    fence.reject(new Error('decode failed'));
    await assert.rejects(second, /decode failed/);
    assert.equal(stage.renderable, false);
});
