import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const { Renderer, initWebGPU, configureCanvas } = require(resolve('.framework-test/client/renderer.js'));

function mockFrames() {
    let nextId = 1;
    const pending = new Map();
    globalThis.requestAnimationFrame = callback => {
        const id = nextId++;
        pending.set(id, callback);
        return id;
    };
    globalThis.cancelAnimationFrame = id => pending.delete(id);
    return {
        pending,
        tick(time) {
            const callbacks = [...pending.values()];
            pending.clear();
            for (const callback of callbacks) callback(time);
        },
    };
}

function mockGPU(gpu) {
    Object.defineProperty(globalThis, 'navigator', {
        configurable: true,
        value: { gpu },
    });
}

test('initialization preserves the network default and local storage limit', async () => {
    const device = {};
    const requests = [];
    const adapter = {
        limits: { maxStorageBuffersPerShaderStage: 10 },
        async requestDevice(...args) { requests.push(args); return device; },
    };
    mockGPU({ async requestAdapter() { return adapter; } });
    assert.equal(await initWebGPU(), device);
    assert.equal(await initWebGPU(10), device);
    assert.deepEqual(requests, [[], [{ requiredLimits: { maxStorageBuffersPerShaderStage: 10 } }]]);
    adapter.limits.maxStorageBuffersPerShaderStage = 8;
    assert.equal(await initWebGPU(), device);
    await assert.rejects(initWebGPU(10), /Local simulation needs 10/);
    assert.equal(requests.length, 3);
});

test('missing WebGPU or adapter rejects initialization', async () => {
    mockGPU(undefined);
    await assert.rejects(initWebGPU(), /WebGPU unavailable/);
    mockGPU({ async requestAdapter() { return null; } });
    await assert.rejects(initWebGPU(), /No WebGPU adapter/);
});

test('canvas uses the preferred format and same device', () => {
    const device = {};
    const configurations = [];
    const context = { configure(value) { configurations.push(value); } };
    mockGPU({ getPreferredCanvasFormat() { return 'bgra8unorm'; } });
    const canvas = { getContext(type) { assert.equal(type, 'webgpu'); return context; } };
    assert.deepEqual(configureCanvas(device, canvas), { context, format: 'bgra8unorm' });
    assert.deepEqual(configurations, [{ device, format: 'bgra8unorm', alphaMode: 'opaque' }]);
    assert.throws(() => configureCanvas(device, { getContext() { return null; } }), /canvas context/);
});

test('renderer starts explicitly, draws once per frame, stops and restarts cleanly', () => {
    const frames = mockFrames();
    const draws = [];
    class Probe extends Renderer {
        draw(time, deltaTime) { draws.push([time, deltaTime]); }
    }
    const renderer = new Probe();
    assert.equal(frames.pending.size, 0);
    renderer.start();
    renderer.start();
    assert.equal(frames.pending.size, 1);
    frames.tick(100);
    frames.tick(116);
    assert.deepEqual(draws, [[100, 0], [116, 16]]);
    renderer.stop();
    renderer.stop();
    assert.equal(frames.pending.size, 0);
    frames.tick(132);
    renderer.start();
    frames.tick(200);
    assert.deepEqual(draws.at(-1), [200, 0]);
    renderer.stop();
});

test('stopping from draw or throwing does not schedule another frame', () => {
    const frames = mockFrames();
    class Stopping extends Renderer {
        draw() { this.stop(); }
    }
    class Failing extends Renderer {
        draw() { throw new Error('draw failed'); }
    }
    const stopping = new Stopping();
    stopping.start();
    frames.tick(1);
    assert.equal(frames.pending.size, 0);
    const failing = new Failing();
    failing.start();
    assert.throws(() => frames.tick(2), /draw failed/);
    assert.equal(frames.pending.size, 0);
});
