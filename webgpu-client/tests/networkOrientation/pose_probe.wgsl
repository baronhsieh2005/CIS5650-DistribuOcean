struct SelectedPoseProbe {
    positionAndActive: vec4<f32>,
    orientationQuat: vec4<f32>,
    worldVertex: vec4<f32>,
    worldNormal: vec4<f32>,
};

@group(2) @binding(0) var<storage, read> poseCurrent: array<NetworkBoidState>;
@group(2) @binding(1) var<storage, read_write> poseOutput: array<SelectedPoseProbe>;

@compute @workgroup_size(64)
fn probeSelectedPose(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= arrayLength(&poseCurrent)) { return; }
    let selected = interpolateNetworkBoid(slot, poseCurrent[slot]);
    poseOutput[slot] = SelectedPoseProbe(selected.positionAndActive, selected.orientationQuat,
        vec4<f32>(networkWorldPosition(selected.positionAndActive.xyz, selected.orientationQuat,
            vec3<f32>(1.0, 0.2, 0.4)), 1.0),
        vec4<f32>(networkWorldNormal(selected.orientationQuat, normalize(vec3<f32>(0.2, 0.5, 0.3))), 0.0));
}
