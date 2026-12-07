struct OrientationProbeInput {
    previous: vec4<f32>,
    current: vec4<f32>,
    directionAndFactor: vec4<f32>,
    operation: vec4<u32>,
};

struct OrientationProbeOutput {
    orientation: vec4<f32>,
    forward: vec4<f32>,
    up: vec4<f32>,
    side: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> orientationInputs: array<OrientationProbeInput>;
@group(0) @binding(1) var<storage, read_write> orientationOutputs: array<OrientationProbeOutput>;

fn writeOrientationProbe(index: u32, orientation: vec4<f32>) {
    orientationOutputs[index] = OrientationProbeOutput(orientation,
        vec4<f32>(rotateNetworkVector(orientation, vec3<f32>(0.0, 0.0, 1.0)), 0.0),
        vec4<f32>(rotateNetworkVector(orientation, vec3<f32>(0.0, 1.0, 0.0)), 0.0),
        vec4<f32>(rotateNetworkVector(orientation, vec3<f32>(1.0, 0.0, 0.0)), 0.0));
}

@compute @workgroup_size(64)
fn probeOrientation(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= arrayLength(&orientationInputs)) { return; }
    let input = orientationInputs[index];
    var orientation: vec4<f32>;
    switch input.operation.x {
        case 0u: { orientation = initializeNetworkOrientation(input.directionAndFactor.xyz); }
        case 1u: { orientation = transportNetworkOrientation(input.previous, input.directionAndFactor.xyz); }
        case 2u: { orientation = interpolateNetworkOrientation(input.previous, input.current, input.directionAndFactor.w); }
        default: { orientation = networkRenderOrientation(input.current); }
    }
    writeOrientationProbe(index, orientation);
}

@compute @workgroup_size(1)
fn probeOrientationPath() {
    var orientation = vec4<f32>(0.0);
    for (var index = 0u; index < arrayLength(&orientationInputs); index += 1u) {
        let forward = orientationInputs[index].directionAndFactor.xyz;
        if (index == 0u) { orientation = initializeNetworkOrientation(forward); }
        else { orientation = transportNetworkOrientation(orientation, forward); }
        writeOrientationProbe(index, orientation);
    }
}
