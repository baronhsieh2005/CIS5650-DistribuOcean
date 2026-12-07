import { NETWORK_SWIM_AMPLITUDE, NETWORK_SWIM_FREQUENCY_HZ, NETWORK_SWIM_START_Z,
    NETWORK_SWIM_TAIL_Z, NETWORK_SWIM_WAVE_RADIANS } from '../config';

export function selectNetworkSwimming(params: URLSearchParams): boolean {
    const values = params.getAll('swim');
    if (values.length > 1 || values.some(value => value !== '0' && value !== '1')) {
        throw new RangeError('swim must be 0 or 1 and specified only once');
    }
    return values[0] !== '0';
}

export function networkSwimmingPhase(time: number, origin: number): number {
    const elapsed = time - origin;
    if (!Number.isFinite(time) || !Number.isFinite(origin) || !Number.isFinite(elapsed)) {
        throw new RangeError('Invalid swimming frame time');
    }
    // Reduce in CPU double precision before the phase enters the float32 uniform.
    // Runtime timestamps are monotonic; signed reduction also keeps probes bounded.
    const fraction = (elapsed * (NETWORK_SWIM_FREQUENCY_HZ / 1000)) % 1;
    const wrapped = fraction < 0 ? fraction + 1 : fraction;
    return wrapped === 0 || wrapped === 1 ? 0 : wrapped * (2 * Math.PI);
}

export function networkSwimmingReport(enabled: boolean) {
    return { version: 1, variant: 'procedural-tail-wave-v1', enabled,
        method: 'local-x-traveling-wave', frequencyHz: NETWORK_SWIM_FREQUENCY_HZ,
        amplitudeModelUnits: NETWORK_SWIM_AMPLITUDE,
        appliedAmplitudeModelUnits: enabled ? NETWORK_SWIM_AMPLITUDE : 0,
        startZ: NETWORK_SWIM_START_Z, tailZ: NETWORK_SWIM_TAIL_Z,
        waveRadians: NETWORK_SWIM_WAVE_RADIANS,
        timing: { source: 'frame performance.now', origin: 'first frame uniform update',
            phase: 'CPU-double modulo one cycle', packetDriven: false },
        slotPhase: { input: 'original client packet slot', method: 'multiplicative-u32-high24',
            multiplier: 2654435761, globalBoidIdentity: false } };
}
