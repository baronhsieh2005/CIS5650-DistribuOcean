import { NetworkStage } from '../../src/stage/networkStage.ts';
import { checkedGpuWork } from '../../src/renderers/networkDecoder.ts';
import { NetworkBoidRenderer } from '../../src/renderers/networkBoidRenderer.ts';
import { reconstructNetworkCamera } from '../../src/stage/networkCameraMath.ts';
import { packetDecodeComputeSrc, networkBoidRenderSrc } from '../../src/shaders/shaders.ts';
import { initWebGPU } from '../../src/renderer.ts';
import probeSource from './interpolation_probe.wgsl?raw';

const canvas = document.querySelector('#probeCanvas');
const result = document.querySelector('#result');
const width = canvas.width;
const height = canvas.height;
const bytesPerRow = width * 4;
const capacity = 6;
const stateBytes = capacity * 32;
const probeBytes = capacity * 64;
const aspect = 2;
const cameraDistance = 20;
const nearPlane = 0.1;
const far = 1000;
const sy = 1 / Math.tan(Math.PI / 8);
const sx = sy / aspect;
const a = -(far + nearPlane) / (far - nearPlane);
const b = -2 * far * nearPlane / (far - nearPlane);
const camera = {
    position: [0, -cameraDistance, 0],
    inverseProjView: new Float32Array([
        1 / sx, 0, 0, 0,
        0, 0, 1 / sy, 0,
        0, -cameraDistance / b, 0, 1 / b,
        0, 1 - cameraDistance * a / b, 0, a / b,
    ]),
    maxDepth: 40,
};
const radial = 32768;
const free = [-1, -1, -1];
const stationary = [0, 0, 0];
const defaultOrientation = [0.5, 0.5, 0.5, 0.5];
let passedGroups = 0;
const authoritativeGroups = new WeakMap();

function authoritativeGroup(stage) {
    let group = authoritativeGroups.get(stage);
    if (!group) { group = stage.interpolation.createBindGroup(stage.boids); authoritativeGroups.set(stage, group); }
    return group;
}

function assert(condition, message) {
    if (!condition) throw new Error(message);
}

function near(actual, expected, message) {
    assert(Number.isFinite(actual) && Math.abs(actual - expected) < 0.0002, `${message}: ${actual} != ${expected}`);
}

function pass(message) {
    ++passedGroups;
    result.textContent += `\nPASS: ${message}`;
}

function packet(sequence, updates, additions) {
    const updateBytes = new Uint8Array(updates.length * 6);
    const updateView = new DataView(updateBytes.buffer);
    updates.forEach((delta, i) => delta.forEach((value, axis) => updateView.setInt16(i * 6 + axis * 2, value, true)));
    const newBytes = new Uint8Array(additions.length * 6);
    const newView = new DataView(newBytes.buffer);
    additions.forEach(([modeAndSlot, x, y, depth = radial], i) => {
        newView.setUint16(i * 6, modeAndSlot, true);
        newView.setUint8(i * 6 + 2, x);
        newView.setUint8(i * 6 + 3, y);
        newView.setUint16(i * 6 + 4, depth, true);
    });
    return {
        update: { header: { sequence, byteLength: updateBytes.byteLength }, bytes: updateBytes },
        newBoids: { header: { sequence, byteLength: newBytes.byteLength, camera }, bytes: newBytes },
    };
}

function expectedPosition(x, y) {
    const ray = [(2 * x / 255 - 1) / sx, 1, (2 * y / 255 - 1) / sy];
    const scale = radial * camera.maxDepth / 65535 / Math.hypot(...ray);
    return ray.map((value, axis) => value * scale + camera.position[axis]);
}

function project(position) {
    const depth = position[1] + cameraDistance;
    const viewportHeight = width / aspect;
    return [width * (sx * position[0] / depth + 1) / 2,
        (height - viewportHeight) / 2 + viewportHeight * (1 - sy * position[2] / depth) / 2];
}

function drawn(bytes, x, y) {
    const pixelX = Math.floor(x);
    const pixelY = Math.floor(y);
    assert(pixelX >= 0 && pixelX < width && pixelY >= 0 && pixelY < height, 'Expected probe point is outside the canvas');
    const offset = pixelY * bytesPerRow + pixelX * 4;
    return bytes[offset] > 35 || bytes[offset + 1] > 35 || bytes[offset + 2] > 35;
}

function expectAt(bytes, position, visible, message, shiftX = 0) {
    const [x, y] = project(position);
    assert(drawn(bytes, x + shiftX, y) === visible, `${message} at (${(x + shiftX).toFixed(1)}, ${y.toFixed(1)})`);
}

function expectEmpty(bytes) {
    for (let y = 0; y < height; ++y) {
        for (let x = 0; x < width; ++x) assert(!drawn(bytes, x, y), 'Inactive state produced geometry');
    }
}

function expectLetterbox(bytes) {
    for (let y = 0; y < height; ++y) {
        if (y >= height / 4 && y < height * 3 / 4) continue;
        for (let x = 0; x < width; ++x) assert(!drawn(bytes, x, y), 'Geometry escaped the fitted viewport');
    }
}

function prepareClock(stage) {
    // Deterministic probe timing; these are not measured network timestamps.
    stage.interpolation.complete(100);
    stage.interpolation.complete(200);
}

function expectSameBytes(before, after, message) {
    assert(before.length === after.length, `${message}: byte count changed`);
    for (let i = 0; i < before.length; ++i) assert(before[i] === after[i], `${message}: byte ${i} changed`);
}

async function mappedBytes(buffer) {
    await buffer.mapAsync(GPUMapMode.READ);
    try {
        return new Uint8Array(buffer.getMappedRange()).slice();
    } finally {
        buffer.unmap();
    }
}

async function readStates(device, stage, readback) {
    return checkedGpuWork(device, async () => {
        const encoder = device.createCommandEncoder({ label: 'authoritative interpolation state probe' });
        encoder.copyBufferToBuffer(stage.boids.previousState, 0, readback, 0, stateBytes);
        encoder.copyBufferToBuffer(stage.boids.nextState, 0, readback, stateBytes, stateBytes);
        device.queue.submit([encoder.finish()]);
        return mappedBytes(readback);
    });
}

async function makeProbe(device, stage) {
    return checkedGpuWork(device, async () => {
        const module = device.createShaderModule({ label: 'production interpolation helper probe',
            code: `${networkBoidRenderSrc}\n${probeSource}` });
        const info = await module.getCompilationInfo();
        const errors = info.messages.filter(message => message.type === 'error');
        assert(errors.length === 0, errors.map(message => message.message).join('\n'));
        const pipeline = await device.createComputePipelineAsync({ label: 'production interpolation helper probe',
            layout: 'auto', compute: { module, entryPoint: 'probeInterpolation' } });
        const alpha = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const output = device.createBuffer({ size: probeBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const readback = device.createBuffer({ size: probeBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const groups = [
            device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
                { binding: 0, resource: { buffer: stage.camera.buffer } },
            ] }),
            device.createBindGroup({ layout: pipeline.getBindGroupLayout(1), entries: [
                { binding: 0, resource: { buffer: stage.boids.previousState } },
                { binding: 1, resource: { buffer: stage.boids.newBoidMap } },
                { binding: 2, resource: { buffer: alpha } },
            ] }),
            device.createBindGroup({ layout: pipeline.getBindGroupLayout(2), entries: [
                { binding: 0, resource: { buffer: stage.boids.nextState } },
                { binding: 1, resource: { buffer: output } },
            ] }),
        ];
        return {
            async sample(factor) {
                return checkedGpuWork(device, async () => {
                    device.queue.writeBuffer(alpha, 0, new Float32Array([factor, 0, 0, 0]));
                    const encoder = device.createCommandEncoder({ label: 'interpolation helper samples' });
                    const pass = encoder.beginComputePass();
                    pass.setPipeline(pipeline);
                    groups.forEach((group, index) => pass.setBindGroup(index, group));
                    pass.dispatchWorkgroups(Math.ceil(capacity / 64));
                    pass.end();
                    encoder.copyBufferToBuffer(output, 0, readback, 0, probeBytes);
                    device.queue.submit([encoder.finish()]);
                    const bytes = await mappedBytes(readback);
                    return { values: new Float32Array(bytes.buffer), words: new Uint32Array(bytes.buffer) };
                });
            },
            destroy() { alpha.destroy(); output.destroy(); readback.destroy(); },
        };
    });
}

function expectSample(sample, slot, position, orientation, message) {
    position.forEach((value, axis) => near(sample.values[slot * 16 + axis], value, `${message}, position ${axis}`));
    orientation.forEach((value, axis) => near(sample.values[slot * 16 + 4 + axis], value, `${message}, orientation ${axis}`));
}

function expectInactive(sample, slot) {
    near(sample.values[slot * 16 + 3], 0, `Inactive slot ${slot} became active`);
    [2, 2, 2, 1].forEach((value, axis) => near(sample.values[slot * 16 + 8 + axis], value, `Inactive slot ${slot} clipping`));
}

async function render(device, context, renderer, stage, readback, alpha) {
    assert(stage.renderable && stage.camera.ready, 'Stage must be renderable after successful decoding');
    return checkedGpuWork(device, async () => {
        stage.interpolation.update(200 + 100 * alpha);
        const texture = context.getCurrentTexture();
        const encoder = device.createCommandEncoder({ label: 'network interpolation render probe' });
        renderer.draw(encoder, stage.boids.nextState, stage.drawCount, stage.camera.viewport(width, height),
            stage.camera.bindGroup, authoritativeGroup(stage));
        encoder.copyTextureToBuffer({ texture }, { buffer: readback, bytesPerRow }, [width, height]);
        device.queue.submit([encoder.finish()]);
        return mappedBytes(readback);
    });
}

async function renderOverride(device, context, renderer, stage, readback, bindGroup, depth) {
    return checkedGpuWork(device, async () => {
        stage.interpolation.update(250);
        const texture = context.getCurrentTexture();
        const encoder = device.createCommandEncoder({ label: 'network interpolation camera override probe' });
        const pass = encoder.beginRenderPass({
            colorAttachments: [{ view: texture.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
        });
        const viewport = stage.camera.viewport(width, height);
        pass.setViewport(viewport.x, viewport.y, viewport.width, viewport.height, 0, 1);
        renderer.drawBoids(pass, stage.boids.nextState, stage.drawCount, bindGroup, authoritativeGroup(stage));
        pass.end();
        encoder.copyTextureToBuffer({ texture }, { buffer: readback, bytesPerRow }, [width, height]);
        device.queue.submit([encoder.finish()]);
        return mappedBytes(readback);
    });
}

async function run() {
    const device = await initWebGPU();
    const context = canvas.getContext('webgpu');
    assert(context, 'WebGPU canvas unavailable');
    const uncaptured = [];
    device.addEventListener('uncapturederror', event => uncaptured.push(event.error.message));
    let stage, renderer, probe, pixels, states, overrideBuffer, overrideDepth;
    let disabledStage, disabledRenderer;
    try {
        const format = 'rgba8unorm';
        await checkedGpuWork(device, async () => {
            context.configure({ device, format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
                alphaMode: 'opaque' });
            pixels = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
            states = device.createBuffer({ size: stateBytes * 2, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        });
        stage = await NetworkStage.create(device, capacity, packetDecodeComputeSrc);
        assert(!stage.renderable, 'Stage unexpectedly renderable before first packet');
        await checkedGpuWork(device, async () => {
            renderer = new NetworkBoidRenderer(device, context, canvas, stage.camera, format, stage.interpolation);
        });
        probe = await makeProbe(device, stage);
        const initial = expectedPosition(160, 128);
        const other = expectedPosition(64, 128);
        const polar = [0, -cameraDistance, radial * camera.maxDepth / 65535];
        const midpoint = [initial[0], initial[1], initial[2] + 3];
        const current = [initial[0], initial[1], initial[2] + 6];

        await stage.decode(packet(0, [free, free, free, free], [[0, 160, 128], [0x8001, 0, 255], [3, 64, 128]]));
        assert(stage.interpolation.factor(performance.now()) === 1, 'First packet invented an earlier interval');
        for (const alpha of [0, 0.5, 1]) {
            const sample = await probe.sample(alpha);
            expectSample(sample, 0, [...initial, 1], defaultOrientation, 'View-encoded first position');
            expectSample(sample, 1, [...polar, 1], defaultOrientation, 'Polar-encoded first position');
            assert(sample.words[12] === 1 && sample.words[28] === 1, 'New-slot map missing');
            for (const slot of [2, 4, 5]) expectInactive(sample, slot);
        }
        let bytes = await render(device, context, renderer, stage, pixels, 0);
        expectAt(bytes, initial, true, 'First packet missing');
        expectAt(bytes, other, true, 'Sparse active slot missing');
        expectAt(bytes, [initial[0] + 1.1, initial[1], initial[2]], false, 'Proxy exceeded its scaled geometry bound');
        expectAt(bytes, [0, 0, 0], false, 'Inactive slot produced phantom geometry');
        expectLetterbox(bytes);
        pass('view/polar initialization, first packet, sparse inactive clipping and fixed scene-space orientation fallback');

        await stage.decode(packet(1, [[0, 0, 6144], [2048, 0, 0], free, stationary], []));
        prepareClock(stage);
        const before = await readStates(device, stage, states);
        const mapBefore = (await probe.sample(0)).words.filter((_, index) => index % 16 === 12);
        for (const [alpha, expected] of [[0, initial], [0.5, midpoint], [1, current]]) {
            const sample = await probe.sample(alpha);
            expectSample(sample, 0, [...expected, 1], defaultOrientation, `View slot alpha ${alpha}`);
            expectSample(sample, 1, [2 * alpha, polar[1], polar[2], 1], defaultOrientation, `Polar slot alpha ${alpha}`);
            expectSample(sample, 3, [...other, 1], defaultOrientation, 'Stationary slot');
            for (const slot of [2, 4, 5]) expectInactive(sample, slot);
        }
        pass('production WGSL endpoints and midpoint for both encodings; unknown rotation does not bypass position interpolation');

        for (const [alpha, expected] of [[0, initial], [0.5, midpoint], [1, current]]) {
            bytes = await render(device, context, renderer, stage, pixels, alpha);
            expectAt(bytes, expected, true, `Missing rendered position at alpha ${alpha}`);
            for (const unused of [initial, midpoint, current]) {
                if (unused !== expected) expectAt(bytes, unused, false, `Stale or future position at alpha ${alpha}`);
            }
            expectAt(bytes, other, true, 'Stationary slot moved');
            expectAt(bytes, [expected[0], expected[1], expected[2] + 1.1], false, 'Proxy exceeded its scaled geometry bound');
            expectAt(bytes, [expected[0] + 1.1, expected[1], expected[2]], false, 'Proxy used the old unscaled triangle');
            expectLetterbox(bytes);
        }
        pass('actual indexed network pipeline renders alpha 0, 0.5 and 1 with the fixed unknown-heading fallback');

        await checkedGpuWork(device, async () => {
            const { viewProjection, right, up } = reconstructNetworkCamera(camera);
            const uniforms = new Float32Array(24);
            uniforms.set(viewProjection);
            for (let column = 0; column < 4; ++column) uniforms[column * 4] += 0.25 * viewProjection[column * 4 + 3];
            uniforms.set([...right, 0], 16);
            uniforms.set([...up, 0], 20);
            overrideBuffer = device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
            overrideDepth = device.createTexture({ size: [width, height], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
            device.queue.writeBuffer(overrideBuffer, 0, uniforms);
            const bindGroup = device.createBindGroup({ layout: stage.camera.layout,
                entries: [{ binding: 0, resource: { buffer: overrideBuffer } }] });
            bytes = await renderOverride(device, context, renderer, stage, pixels, bindGroup, overrideDepth);
        });
        expectAt(bytes, midpoint, true, 'Camera override lost interpolation group', width / 8);
        expectAt(bytes, midpoint, false, 'Camera override was ignored');
        expectLetterbox(bytes);
        pass('drawBoids keeps interpolation bindings with an explicit per-view camera override');

        bytes = await render(device, context, renderer, stage, pixels, -1);
        expectAt(bytes, initial, true, 'Pre-completion frame did not clamp to alpha 0');
        bytes = await render(device, context, renderer, stage, pixels, 2);
        expectAt(bytes, current, true, 'Late frame did not hold the endpoint');
        expectAt(bytes, [current[0], current[1], current[2] + 2], false, 'I1 extrapolated past the endpoint');
        pass('timing upload clamps early frames and holds the latest endpoint without extrapolation');

        expectSameBytes(before, await readStates(device, stage, states), 'Authoritative previous/current state');
        const mapAfter = (await probe.sample(1)).words.filter((_, index) => index % 16 === 12);
        expectSameBytes(mapBefore, mapAfter, 'New-slot map');
        pass('repeated presentation draws leave both authoritative state buffers and slot map unchanged');

        const reused = expectedPosition(64, 176);
        const falseMidpoint = current.map((value, axis) => (value + reused[axis]) / 2);
        await stage.decode(packet(2, [free, stationary, free, stationary], [[0, 64, 176]]));
        prepareClock(stage);
        for (const alpha of [0, 0.5, 1]) {
            const sample = await probe.sample(alpha);
            expectSample(sample, 0, [...reused, 1], defaultOrientation, 'Reused active slot');
            assert(sample.words[12] === 1, 'Active-slot reuse map was not set');
            bytes = await render(device, context, renderer, stage, pixels, alpha);
            expectAt(bytes, reused, true, 'Reused slot did not use current position');
            expectAt(bytes, falseMidpoint, false, 'Reused slot blended different occupants');
            expectAt(bytes, other, true, 'Reuse disturbed unrelated slot');
        }
        pass('direct reuse of a previously active slot bypasses interpolation at every alpha');

        await stage.decode(packet(3, [free], []));
        prepareClock(stage);
        for (const alpha of [0, 0.5, 1]) {
            const sample = await probe.sample(alpha);
            for (let slot = 0; slot < capacity; ++slot) expectInactive(sample, slot);
            expectEmpty(await render(device, context, renderer, stage, pixels, alpha));
        }
        await stage.decode(packet(4, [], []));
        prepareClock(stage);
        expectEmpty(await render(device, context, renderer, stage, pixels, 0));
        pass('explicit removal, shrinking high-water mark and empty packets hide fish immediately');

        await stage.decode(packet(5, [free], [[0, 160, 128]]));
        prepareClock(stage);
        bytes = await render(device, context, renderer, stage, pixels, 0);
        expectAt(bytes, initial, true, 'Re-entry after removal retained an old occupant');
        expectAt(bytes, reused, false, 'Re-entry left earlier position visible');
        await checkedGpuWork(device, async () => {
            // Isolate the defensive previous-inactive guard from the independent new-slot guard.
            device.queue.writeBuffer(stage.boids.newBoidMap, 0, new Uint32Array(capacity));
            await device.queue.onSubmittedWorkDone();
        });
        for (const alpha of [0, 0.5, 1]) {
            const sample = await probe.sample(alpha);
            assert(sample.words[12] === 0, 'Defensive fixture still marked new');
            expectSample(sample, 0, [...initial, 1], defaultOrientation, 'Previous-inactive guard');
        }
        pass('re-entry and isolated previous-inactive guard use the current endpoint');

        disabledStage = await NetworkStage.create(device, capacity, packetDecodeComputeSrc, false);
        await checkedGpuWork(device, async () => {
            disabledRenderer = new NetworkBoidRenderer(device, context, canvas, disabledStage.camera, format, disabledStage.interpolation);
        });
        await disabledStage.decode(packet(0, [free], [[0, 160, 128]]));
        await disabledStage.decode(packet(1, [[0, 0, 6144]], []));
        prepareClock(disabledStage);
        for (const time of [100, 200, 250, 300]) assert(disabledStage.interpolation.factor(time) === 1, 'Disabled mode did not select current state');
        bytes = await render(device, context, disabledRenderer, disabledStage, pixels, 0);
        expectAt(bytes, current, true, 'Disabled mode did not render current endpoint');
        expectAt(bytes, initial, false, 'Disabled mode rendered the previous endpoint');
        pass('disabled comparison mode renders current state through the same network pipeline');

        await device.queue.onSubmittedWorkDone();
        assert(uncaptured.length === 0, uncaptured.join('\n'));
        pass('no reported WebGPU validation or uncaptured errors');
        result.textContent += `\nAll ${passedGroups} network interpolation GPU test groups passed`;
        result.dataset.status = 'passed';
    } finally {
        renderer?.destroy();
        disabledRenderer?.destroy();
        stage?.dispose();
        disabledStage?.dispose();
        probe?.destroy();
        pixels?.destroy();
        states?.destroy();
        overrideBuffer?.destroy();
        overrideDepth?.destroy();
        context.unconfigure();
        device.destroy();
    }
}

run().catch(error => {
    result.textContent += `\nFAIL: ${error.stack ?? error}`;
    result.dataset.status = 'failed';
});
