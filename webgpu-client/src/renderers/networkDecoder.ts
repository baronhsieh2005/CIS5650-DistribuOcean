import type { NetworkPacket } from '../network/cudaPacket';
import { NetworkBoidState } from './networkBoidState';

export async function checkedGpuWork<T>(device: GPUDevice, work: () => Promise<T>): Promise<T> {
    device.pushErrorScope('internal');
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    try {
        return await work();
    } finally {
        const errors = await Promise.all([
            device.popErrorScope(),
            device.popErrorScope(),
            device.popErrorScope(),
        ]);
        const error = errors.find(value => value !== null);
        if (error) throw new Error(`WebGPU: ${error.message}`);
    }
}

export async function createNetworkDecoder(device: GPUDevice, slotCapacity: number,
    shaderSource: string): Promise<NetworkBoidState> {
    let state: NetworkBoidState | undefined;
    try {
        return await checkedGpuWork(device, async () => {
            state = new NetworkBoidState(device, slotCapacity);
            const module = device.createShaderModule({ label: 'network packet decoder', code: shaderSource });
            const info = await module.getCompilationInfo();
            const errors = info.messages.filter(message => message.type === 'error');
            if (errors.length > 0) throw new Error(errors.map(message => message.message).join('\n'));
            const makePipeline = (entryPoint: string) => device.createComputePipelineAsync({
                label: entryPoint,
                layout: state!.pipelineLayout,
                compute: { module, entryPoint },
            });
            state.setComputePipelines({
                copyNextToPrevious: await makePipeline('copyNextToPrevious'),
                applyUpdates: await makePipeline('applyUpdates'),
                applyNewBoids: await makePipeline('applyNewBoids'),
            });
            return state;
        });
    } catch (error) {
        state?.destroy();
        throw error;
    }
}

export async function decodeNetworkPacket(device: GPUDevice, state: NetworkBoidState,
    packet: NetworkPacket, beforeCompute?: () => void,
    afterCompute?: (encoder: GPUCommandEncoder, drawBound: number) => void): Promise<number> {
    device.pushErrorScope('internal');
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let drawBound = 0;
    let submissionFailed = false;
    let submissionError: unknown;
    let completion: Promise<void> = Promise.resolve();
    try {
        drawBound = state.compute(packet, beforeCompute, afterCompute);
        // Initialization is part of packet acceptance. Do not publish or ACK a
        // generation merely because its GPU commands finished without API errors.
        completion = Promise.all([device.queue.onSubmittedWorkDone(), state.validateDecode()]).then(() => undefined);
    } catch (error) {
        submissionFailed = true;
        submissionError = error;
    }
    // Close this submission's scopes before XR can encode another frame.
    const scopes = [device.popErrorScope(), device.popErrorScope(), device.popErrorScope()];
    const results = await Promise.allSettled([completion, ...scopes]);
    if (submissionFailed) {
        state.invalidate();
        throw submissionError;
    }
    for (const result of results) {
        if (result.status === 'rejected') {
            state.invalidate();
            throw result.reason;
        }
        if (result.value) {
            state.invalidate();
            throw new Error(`WebGPU: ${result.value.message}`);
        }
    }
    return drawBound;
}
