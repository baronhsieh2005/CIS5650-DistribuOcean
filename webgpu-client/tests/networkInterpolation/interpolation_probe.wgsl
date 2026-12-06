struct InterpolationProbeResult {
    position: vec4<f32>,
    direction: vec4<f32>,
    vertexPosition: vec4<f32>,
    slotMap: vec4<u32>,
};

@group(2) @binding(0) var<storage, read> probeCurrent: array<NetworkBoidState>;
@group(2) @binding(1) var<storage, read_write> probeResults: array<InterpolationProbeResult>;

@compute @workgroup_size(64)
fn probeInterpolation(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= arrayLength(&probeCurrent)) {
        return;
    }
    let current = probeCurrent[slot];
    let displayed = interpolateNetworkBoid(slot, BoidVertex(current.positionAndActive, current.forwardOrVelocity));
    let vertex = makeBoidVertex(0u, displayed);
    probeResults[slot] = InterpolationProbeResult(displayed.position, displayed.velocity,
        vertex.position, vec4<u32>(newBoidMap[slot], 0u, 0u, 0u));
}
