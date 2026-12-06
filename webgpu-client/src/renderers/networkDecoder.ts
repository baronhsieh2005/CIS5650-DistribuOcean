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
    return checkedGpuWork(device, async () => {
        const state = new NetworkBoidState(device, slotCapacity);
        const module = device.createShaderModule({ label: 'network packet decoder', code: shaderSource });
        const info = await module.getCompilationInfo();
        const errors = info.messages.filter(message => message.type === 'error');
        if (errors.length > 0) throw new Error(errors.map(message => message.message).join('\n'));
        const makePipeline = (entryPoint: string) => device.createComputePipelineAsync({
            label: entryPoint,
            layout: state.pipelineLayout,
            compute: { module, entryPoint },
        });
        state.setComputePipelines({
            copyNextToPrevious: await makePipeline('copyNextToPrevious'),
            applyUpdates: await makePipeline('applyUpdates'),
            applyNewBoids: await makePipeline('applyNewBoids'),
        });
        return state;
    });
}

export async function decodeNetworkPacket(device: GPUDevice, state: NetworkBoidState,
    packet: NetworkPacket, beforeCompute?: () => void): Promise<number> {
    return checkedGpuWork(device, async () => {
        const drawBound = state.compute(packet, beforeCompute);
        await device.queue.onSubmittedWorkDone();
        return drawBound;
    });
}
