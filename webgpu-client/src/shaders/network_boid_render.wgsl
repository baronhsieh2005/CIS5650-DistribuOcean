struct Camera {
    viewProjection: mat4x4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
};

struct NetworkBoidVertex {
    @location(0) positionAndActive: vec4<f32>,
    @location(1) orientationQuat: vec4<f32>,
};

struct NetworkMeshVertex {
    @location(2) position: vec3<f32>,
    @location(3) normal: vec3<f32>,
    @location(4) color: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;

// The single-mesh path uses the defaults. Mixed draws read every fourth state
// through their instance-buffer stride and use this same original slot for I1.
override NETWORK_SLOT_STEP: u32 = 1u;
override NETWORK_SLOT_OFFSET: u32 = 0u;

fn networkWorldPosition(center: vec3<f32>, orientation: vec4<f32>, localPosition: vec3<f32>) -> vec3<f32> {
    return center + rotateNetworkVector(orientation, localPosition * NETWORK_GEOMETRY_SCALE);
}

// Positive uniform geometry scale does not change a normal's direction.
fn networkWorldNormal(orientation: vec4<f32>, localNormal: vec3<f32>) -> vec3<f32> {
    return rotateNetworkVector(orientation, localNormal);
}

fn makeNetworkBoidVertex(localPosition: vec3<f32>, color: vec3<f32>, boid: NetworkBoidState) -> VertexOutput {
    if (boid.positionAndActive.w == 0.0) {
        return VertexOutput(vec4<f32>(2.0, 2.0, 2.0, 1.0), vec3<f32>(0.0));
    }
    let worldPosition = networkWorldPosition(boid.positionAndActive.xyz, boid.orientationQuat, localPosition);
    // Original material colors were merged into the shared static geometry at preparation.
    // The renderer encodes them once for its color attachment; this pass is opaque and unlit.
    return VertexOutput(camera.viewProjection * vec4<f32>(worldPosition, 1.0), color);
}

@vertex
fn networkVertex(@builtin(instance_index) instance: u32, boid: NetworkBoidVertex, mesh: NetworkMeshVertex) -> VertexOutput {
    let slot = instance * NETWORK_SLOT_STEP + NETWORK_SLOT_OFFSET;
    let displayed = interpolateNetworkBoid(slot, NetworkBoidState(boid.positionAndActive, boid.orientationQuat));
    if (displayed.positionAndActive.w == 0.0) {
        return makeNetworkBoidVertex(mesh.position, mesh.color, displayed);
    }
    let localPosition = networkSwimPosition(mesh.position, slot, interpolation.y, interpolation.z);
    return makeNetworkBoidVertex(localPosition, mesh.color, displayed);
}

@fragment
fn fragment(input: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(input.color, 1.0);
}
