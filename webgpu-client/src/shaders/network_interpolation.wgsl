@group(1) @binding(0) var<storage, read> previousState: array<NetworkBoidState>;
@group(1) @binding(1) var<storage, read> newBoidMap: array<u32>;
@group(1) @binding(2) var<uniform> interpolation: vec4<f32>;

fn interpolateNetworkBoid(slot: u32, boid: NetworkBoidState) -> NetworkBoidState {
    let factor = clamp(interpolation.x, 0.0, 1.0);
    let current = NetworkBoidState(boid.positionAndActive, networkRenderOrientation(boid.orientationQuat));
    if (boid.positionAndActive.w == 0.0 || factor == 1.0) {
        return current;
    }
    let previous = previousState[slot];
    if (previous.positionAndActive.w == 0.0 || newBoidMap[slot] != 0u) {
        return current;
    }
    // Unknown rotation does not invalidate otherwise continuous I1 position history.
    let position = vec4f(mix(previous.positionAndActive.xyz, boid.positionAndActive.xyz, factor), boid.positionAndActive.w);
    let orientation = interpolateNetworkOrientation(previous.orientationQuat, boid.orientationQuat, factor);
    return NetworkBoidState(position, orientation);
}
