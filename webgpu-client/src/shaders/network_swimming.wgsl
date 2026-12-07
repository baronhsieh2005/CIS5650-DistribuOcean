fn networkSwimPosition(localPosition: vec3<f32>, slot: u32, phase: f32, amplitude: f32) -> vec3<f32> {
    // Static comparisons and the head avoid the hash and periodic deformation.
    if (amplitude == 0.0 || localPosition.z >= NETWORK_SWIM_START_Z) {
        return localPosition;
    }
    let u = clamp((NETWORK_SWIM_START_Z - localPosition.z) /
        (NETWORK_SWIM_START_Z - NETWORK_SWIM_TAIL_Z), 0.0, 1.0);
    // Use the packet slot, not the draw-local index of one species. u32 overflow
    // is intentional; the high 24 bits convert exactly before scaling to radians.
    let phaseBits = (slot * 2654435761u) >> 8u;
    let slotPhase = f32(phaseBits) * (NETWORK_SWIM_TWO_PI / 16777216.0);
    let angle = phase - NETWORK_SWIM_WAVE_RADIANS * u + slotPhase;
    // Keep sine within its specified [-pi, pi] accuracy interval on each GPU.
    let radians = angle - NETWORK_SWIM_TWO_PI * floor((angle + NETWORK_SWIM_TWO_PI * 0.5) / NETWORK_SWIM_TWO_PI);
    let offset = amplitude * u * u * sin(radians);
    return vec3f(localPosition.x + offset, localPosition.y, localPosition.z);
}
