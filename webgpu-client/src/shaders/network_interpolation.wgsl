struct NetworkBoidState {
    positionAndActive: vec4<f32>,
    forwardOrVelocity: vec4<f32>,
};

@group(1) @binding(0) var<storage, read> previousState: array<NetworkBoidState>;
@group(1) @binding(1) var<storage, read> newBoidMap: array<u32>;
@group(1) @binding(2) var<uniform> interpolation: vec4<f32>;

fn interpolateNetworkBoid(slot: u32, boid: BoidVertex) -> BoidVertex {
    let factor = clamp(interpolation.x, 0.0, 1.0);
    if (boid.position.w == 0.0 || factor == 1.0) {
        return boid;
    }
    let previous = previousState[slot].positionAndActive;
    if (previous.w == 0.0 || newBoidMap[slot] != 0u) {
        return boid;
    }
    let position = vec4<f32>(mix(previous.xyz, boid.position.xyz, factor), boid.position.w);
    return BoidVertex(position, boid.velocity);
}

@vertex
fn networkVertex(@builtin(vertex_index) vertexIndex: u32,
    @builtin(instance_index) slot: u32, boid: BoidVertex) -> VertexOutput {
    return makeBoidVertex(vertexIndex, interpolateNetworkBoid(slot, boid));
}
