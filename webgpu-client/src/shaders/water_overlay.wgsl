struct WaterUniforms {
    time: f32,
    padding: vec3<f32>,
};

@group(0) @binding(0) var<uniform> water: WaterUniforms;

struct WaterVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn waterVertex(@builtin(vertex_index) index: u32) -> WaterVertexOutput {
    let positions = array<vec2<f32>, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    let position = positions[index];
    return WaterVertexOutput(vec4f(position, 0.0, 1.0), position * 0.5 + vec2f(0.5));
}

@fragment
fn waterFragment(input: WaterVertexOutput) -> @location(0) vec4<f32> {
    let time = water.time;
    return vec4f(0.0, 0.0, 1.0, 0.3);
}
