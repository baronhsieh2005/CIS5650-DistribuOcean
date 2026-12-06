import { NetworkCamera } from '../../src/stage/networkCamera.ts';
import { checkedGpuWork } from '../../src/renderers/networkDecoder.ts';
import { receiveNetworkMessage } from '../../src/network/packetWire.ts';
import { setNetworkPacketCallback } from '../../src/network/cudaPacket.ts';
import shaderSource from './camera_probe.wgsl?raw';
import fixtures from './cameraFixtures.json';

const result = document.querySelector('#result');
const width = 128;
const height = 128;
const bytesPerRow = width * 4;

function assert(condition, message) {
    if (!condition) throw new Error(message);
}

function packetCamera(fixture) {
    let metadata;
    setNetworkPacketCallback(packet => { metadata = packet.newBoids.header.camera; });
    const bytes = Uint8Array.from(fixture.wire.match(/../g), value => parseInt(value, 16));
    receiveNetworkMessage(bytes.buffer, 20000);
    assert(metadata, 'Missing camera metadata');
    return metadata;
}

function pixelPosition(matrix, position, viewport) {
    const clip = [0, 1, 2, 3].map(row => matrix[row] * position[0] + matrix[4 + row] * position[1] +
        matrix[8 + row] * position[2] + matrix[12 + row]);
    return [viewport.x + (clip[0] / clip[3] + 1) * viewport.width * 0.5,
        viewport.y + (1 - clip[1] / clip[3]) * viewport.height * 0.5];
}

function hasColor(bytes, x, y, color) {
    for (let row = Math.max(0, Math.floor(y) - 2); row <= Math.min(height - 1, Math.floor(y) + 2); ++row) {
        for (let column = Math.max(0, Math.floor(x) - 2); column <= Math.min(width - 1, Math.floor(x) + 2); ++column) {
            const offset = row * bytesPerRow + column * 4;
            if (color.every((value, i) => bytes[offset + i] === value * 255)) return true;
        }
    }
    return false;
}

async function renderFixture(device, camera, pipeline, fixture) {
    const metadata = packetCamera(fixture);
    const points = [];
    const center = distance => metadata.position.map((value, i) => value + distance * fixture.forward[i]);
    const append = (position, offset, color) => {
        points.push({ position, offset, color });
    };
    append(center(0.15), [0, 0], [1, 0, 0]);
    append(center(4), [0, 0], [0, 0, 1]);
    append(center(4), [0.8, 0], [0, 1, 0]);
    append(center(4), [0, 0.8], [1, 1, 0]);
    append(center(0.05), [0, 0], [1, 0, 1]);

    const data = new Float32Array(points.flatMap(point => [...point.position, ...point.offset, ...point.color]));
    const vertices = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    const colorTexture = device.createTexture({ size: [width, height], format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const depthTexture = device.createTexture({ size: [width, height], format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT });
    const readback = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
        camera.update(metadata);
        device.queue.writeBuffer(vertices, 0, data);
        const viewport = camera.viewport(width, height);
        const encoder = device.createCommandEncoder({ label: 'camera probe' });
        const pass = encoder.beginRenderPass({
            colorAttachments: [{ view: colorTexture.createView(), clearValue: [0, 0, 0, 1], loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: depthTexture.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, camera.bindGroup);
        pass.setVertexBuffer(0, vertices);
        pass.setViewport(viewport.x, viewport.y, viewport.width, viewport.height, 0, 1);
        pass.draw(6, points.length);
        pass.end();
        encoder.copyTextureToBuffer({ texture: colorTexture }, { buffer: readback, bytesPerRow }, [width, height]);
        device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        try {
            const bytes = new Uint8Array(readback.getMappedRange());
            const exactViewport = fixture.aspect >= 1
                ? { x: 0, y: (height - width / fixture.aspect) / 2, width, height: width / fixture.aspect }
                : { x: (width - height * fixture.aspect) / 2, y: 0, width: height * fixture.aspect, height };
            for (const index of [0, 2, 3]) {
                const point = points[index];
                const world = point.position.map((value, i) => value + fixture.right[i] * point.offset[0] + fixture.up[i] * point.offset[1]);
                const [x, y] = pixelPosition(fixture.matrix, world, exactViewport);
                assert(hasColor(bytes, x, y, point.color), `Missing expected camera probe ${index} at ${x}, ${y}`);
            }
            const centerOffset = (height / 2) * bytesPerRow + (width / 2) * 4;
            assert(bytes[centerOffset] === 255 && bytes[centerOffset + 1] === 0 && bytes[centerOffset + 2] === 0,
                'Near marker did not occlude far marker at the center pixel');
            assert(!hasColor(bytes, width / 2, height / 2, [1, 0, 1]), 'Marker before near plane was not clipped');
        } finally {
            readback.unmap();
        }
    } finally {
        vertices.destroy();
        colorTexture.destroy();
        depthTexture.destroy();
        readback.destroy();
    }
}

async function run() {
    assert(navigator.gpu, 'WebGPU unavailable');
    const adapter = await navigator.gpu.requestAdapter();
    assert(adapter, 'WebGPU adapter unavailable');
    const device = await adapter.requestDevice();
    try {
        await checkedGpuWork(device, async () => {
            const camera = new NetworkCamera(device);
            try {
                const module = device.createShaderModule({ label: 'camera probe shader', code: shaderSource });
                const info = await module.getCompilationInfo();
                const errors = info.messages.filter(message => message.type === 'error');
                assert(errors.length === 0, errors.map(error => error.message).join('\n'));
                const pipeline = await device.createRenderPipelineAsync({
                    label: 'camera probe pipeline',
                    layout: device.createPipelineLayout({ bindGroupLayouts: [camera.layout] }),
                    vertex: { module, entryPoint: 'vertex', buffers: [{ arrayStride: 32, stepMode: 'instance', attributes: [
                        { shaderLocation: 0, offset: 0, format: 'float32x3' },
                        { shaderLocation: 1, offset: 12, format: 'float32x2' },
                        { shaderLocation: 2, offset: 20, format: 'float32x3' },
                    ] }] },
                    fragment: { module, entryPoint: 'fragment', targets: [{ format: 'rgba8unorm' }] },
                    primitive: { topology: 'triangle-list' },
                    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
                });
                for (const index of [0, 1, 2]) {
                    await renderFixture(device, camera, pipeline, fixtures[index]);
                    result.textContent += `\nPASS: host fixture ${index} projection, basis, viewport and depth`;
                }
            } finally {
                camera.buffer.destroy();
            }
        });
        result.textContent += '\nAll 3 GPU camera probe groups passed';
        result.dataset.status = 'passed';
    } finally {
        device.destroy();
    }
}

run().catch(error => {
    result.textContent += `\nFAIL: ${error.message ?? error}`;
    result.dataset.status = 'failed';
});
