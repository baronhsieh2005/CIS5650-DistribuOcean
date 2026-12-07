import { NetworkClient } from '../../src/network/networkClient.ts';
import { createNetworkDecoder, decodeNetworkPacket } from '../../src/renderers/networkDecoder.ts';
import { packetDecodeComputeSrc as shaderSource } from '../../src/shaders/shaders.ts';

const result = document.querySelector('#result');
const targetPackets = 12;

function assert(condition, message) {
    if (!condition) throw new Error(message);
}

function initialPosition(camera) {
    const ndc = [128 * 2 / 255 - 1, 128 * 2 / 255 - 1, 1, 1];
    const homogeneous = Array.from({ length: 4 }, (_, row) => ndc.reduce((sum, value, column) =>
        sum + camera.inverseProjView[column * 4 + row] * value, 0));
    assert(Math.abs(homogeneous[3]) > 1e-6, 'Invalid synthetic camera homogeneous coordinate');
    const ray = camera.position.map((value, i) => homogeneous[i] / homogeneous[3] - value);
    const length = Math.hypot(...ray);
    assert(length > 1e-6, 'Invalid synthetic camera ray');
    return camera.position.map((value, i) => value + ray[i] / length * 0x1234 * camera.maxDepth / 65535);
}

async function readSlot(device, state, readback) {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(state.nextState, 0, readback, 0, readback.size);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    try {
        return new Float32Array(readback.getMappedRange().slice(0));
    } finally {
        readback.unmap();
    }
}

async function run() {
    assert(navigator.gpu, 'WebGPU unavailable');
    const adapter = await navigator.gpu.requestAdapter();
    assert(adapter, 'WebGPU adapter unavailable');
    const device = await adapter.requestDevice();
    let state;
    let readback;
    let expected;
    let checked = 0;
    let client;
    let failed = false;
    let passed = false;

    function fail(reason) {
        if (failed || passed) return;
        failed = true;
        result.textContent += `\nFAIL: ${reason}`;
        result.dataset.status = 'failed';
        client?.close(String(reason));
    }

    device.addEventListener('uncapturederror', event => fail(event.error.message));
    void device.lost.then(info => { if (!client?.closed) fail(`GPU device lost: ${info.message || info.reason}`); });
    client = new NetworkClient('ws://127.0.0.1:8765', {
        onAssignment: async assignment => {
            assert(assignment.cameraIndex === 0 && assignment.expectedClients === 1, 'Start the synthetic host with one participant');
            state = await createNetworkDecoder(device, assignment.slotCapacity, shaderSource);
            readback = device.createBuffer({ size: 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
            result.textContent += '\nDecoder initialized; waiting for START';
        },
        onStarted: () => { result.textContent += '\nStreaming started'; },
        onPacket: async packet => {
            const sequence = packet.update.header.sequence;
            if (sequence === 0) {
                assert([...packet.update.bytes].join(',') === '255,255,255,255,255,255', 'Unexpected synthetic initialization update');
                assert([...packet.newBoids.bytes].join(',') === '0,0,128,128,52,18', 'Unexpected synthetic new-boid record');
                expected = initialPosition(packet.newBoids.header.camera);
            } else {
                assert([...packet.update.bytes].join(',') === '0,4,0,254,0,1' && packet.newBoids.bytes.length === 0, 'Unexpected synthetic delta');
                expected = expected.map((value, i) => value + [1, -0.5, 0.25][i]);
            }
            await decodeNetworkPacket(device, state, packet);
            const values = await readSlot(device, state, readback);
            assert(values[3] === 1, `Slot 0 inactive at sequence ${sequence}`);
            expected.forEach((value, i) => assert(Number.isFinite(values[i]) && Math.abs(values[i] - value) < 0.002,
                `Sequence ${sequence}, position ${i}: ${values[i]} != ${value}`));
            if (client.closed) return;
            ++checked;
            result.textContent += `\nPASS: sequence ${sequence} position and active flag`;
            if (checked === targetPackets) {
                setTimeout(() => {
                    if (client.closed || failed) return;
                    passed = true;
                    result.textContent += `\nAll ${targetPackets} live synthetic packet readbacks passed`;
                    result.dataset.status = 'passed';
                    client.close('Test completed');
                }, 0);
            }
        },
        onClosed: reason => {
            if (!passed) fail(reason);
            readback?.destroy();
            device.destroy();
        },
    });
    window.addEventListener('pagehide', () => client.close());
}

run().catch(error => {
    result.textContent += `\nFAIL: ${error.message ?? error}`;
    result.dataset.status = 'failed';
});
