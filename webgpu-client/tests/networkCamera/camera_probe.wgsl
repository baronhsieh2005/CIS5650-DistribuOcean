struct Camera {
    viewProjection: mat4x4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;

@vertex
fn vertex(@builtin(vertex_index) vertexIndex: u32, @location(0) worldCenter: vec3<f32>,
    @location(1) offset: vec2<f32>, @location(2) color: vec3<f32>) -> VertexOutput {
    let corners = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
        vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
    let position = worldCenter + camera.right.xyz * offset.x + camera.up.xyz * offset.y;
    let clip = camera.viewProjection * vec4f(position, 1.0);
    return VertexOutput(vec4f(clip.xy + corners[vertexIndex] * clip.w * 0.06, clip.zw), color);
}

@fragment
fn fragment(input: VertexOutput) -> @location(0) vec4f {
    return vec4f(input.color, 1.0);
}
