struct WaterUniforms {
    inverseProjection: mat4x4f,
    cameraToWorld: mat4x4f,
    cameraPosition: vec3f,
    time: f32,
    forwardY: f32,
    yaw: f32,
    aspect: f32,
    padding: f32,
};

@group(0) @binding(0)
var<uniform> water: WaterUniforms;

struct WaterVertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn waterVertex(
    @builtin(vertex_index) index: u32
) -> WaterVertexOutput {

    let positions = array<vec2f, 3>(
        vec2f(-1.0, -1.0),
        vec2f(3.0, -1.0),
        vec2f(-1.0, 3.0)
    );

    let position = positions[index];

    let uv = vec2f(
        position.x * 0.5 + 0.5,
        0.5 - position.y * 0.5
    );

    return WaterVertexOutput(
        vec4f(position, 0.0, 1.0),
        uv
    );
}

fn random1(x: f32) -> f32 {
    return fract(sin(x * 139.2) * 437235.5421);
}

fn noise1(x: f32) -> f32 {
    let i = floor(x);
    let f = fract(x);

    let u = f * f * (3.0 - 2.0 * f);

    return mix(random1(i), random1(i + 1.0), u);
}

fn random2(p: vec2f) -> f32 {
    return fract(sin(dot(p, vec2f(148.1, 321.9))) * 43968.5453);
}

fn noise2(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);

    let a = random2(i);
    let b = random2(i + vec2f(1.0, 0.0));
    let c = random2(i + vec2f(0.0, 1.0));
    let d = random2(i + vec2f(1.0, 1.0));

    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn worleyNoise(uv: vec2f, time: f32) -> vec2f {
    let scaledUv = uv * 10.0;
    let uvInt = floor(scaledUv);
    let uvFract = fract(scaledUv);

    var minDist1 = 100.0;
    var minDist2 = 100.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let neighbor = vec2f(f32(x), f32(y));
            let cell = uvInt + neighbor;
            let seed = vec2f(random2(cell), random2(cell + vec2f(19.19, 73.73)));
            let point = vec2f(0.5) + 0.4 * sin(seed * 6.2831853 + time * 0.6);
            let diff = neighbor + point - uvFract;
            let dist = length(diff);
            if (dist < minDist1) {
                minDist2 = minDist1;
                minDist1 = dist;
            } else if (dist < minDist2) {
                minDist2 = dist;
            }
        }
    }

    return vec2f(minDist1, minDist2);
}

fn waterHaze(uv: vec2f, time: f32, aspect: f32) -> f32 {
    let p = uv * vec2f(aspect, 1.0);
    let broad = noise2(p * 3.0 + time * vec2f(0.03, -0.02));
    let medium = noise2(p * 6.0 + time * vec2f(-0.04, 0.02));
    let fine = noise2(p * 12.0 + time * vec2f(0.02, 0.03));

    return broad * 0.6 + medium * 0.3 + fine * 0.1;
}

fn caustics(uv: vec2f, time: f32, aspect: f32) -> f32 {
    var p = uv * vec2f(8.0, 8.0 / max(aspect * 1.4, 0.01));
    let warp = vec2f(
        sin(p.y * 1.7 + time * 0.4),
        sin(p.x * 1.9 - time * 0.3)
    );
    p += warp * 0.56;

    let distances = worleyNoise(p * 0.1, time);
    let edge = distances.y - distances.x;
    let core = 1.0 - smoothstep(0.0, 0.04, edge);
    let glow = 1.0 - smoothstep(0.0, 0.15, edge);

    return core * 0.7 + glow * 0.3;
}

fn godRays(
    uv: vec2f,
    time: f32,
    angle: f32,
    aspect: f32,
    yaw: f32
) -> f32 {

    let spread = 1.0 + uv.y * 0.8;

    let rayX = ((uv.x - 0.5) * aspect + uv.y * angle) / spread + yaw * 0.8 + 0.025 * sin(time * 0.35);

    let broad = smoothstep(
        0.40,
        0.85,
        noise1(rayX * 22.0 + time * 0.18)
    );

    let narrow = smoothstep(
        0.55,
        0.90,
        noise1(rayX * 48.0 - time * 0.14 + 17.0)
    );

    let verticalFade = 1.0 - smoothstep(0.0, 0.95, uv.y);

    return (broad * 0.65 + narrow * 0.35) * verticalFade;
}

@fragment
fn fragmentMain(
    input: WaterVertexOutput
) -> @location(0) vec4f {

    let time = water.time;
    let uv = input.uv;
    let forwardY = water.forwardY;

    // Vignette.
    let centeredUv = uv - vec2f(0.5);
    let distance = length(centeredUv);
    let vignette = smoothstep(
        0.25, 0.7, distance
    );

    // Viewing direction.
    let downward = max(-forwardY, 0.0);
    let upward = max(forwardY, 0.0);

    // Water colors.
    let baseColor = vec3f(0.0, 0.20, 0.60);
    let deepColor = vec3f(0.0, 0.02, 0.12);
    let shallowColor = vec3f(0.15, 0.65, 0.85);

    var color = mix(
        baseColor,
        deepColor,
        downward
    );

    color = mix(color, shallowColor, upward);

    // God rays.
    let intensity = godRays(uv, time, 0.35, water.aspect, water.yaw);
    let lightColor = vec3f(0.65, 0.95, 1.0);
    let rayStrength = 0.22 + 0.15 * upward - 0.18 * downward;

    color += lightColor * intensity * rayStrength;

    // Worley Caustics
    let haze = waterHaze(uv, time, water.aspect);
    let hazeColor = vec3f(0.08, 0.15, 0.22);
    let hazeStrength = 0.25;
    color += hazeColor * (haze - 0.5) * hazeStrength;

    color += lightColor * caustics(uv, time, water.aspect) * 0.2;

    // Water opacity.
    let alpha = clamp(
        0.1 + 0.2 * vignette
        + 0.45 * downward
        - 0.05 * upward,
        0.0,
        0.4
    );

    return vec4f(color, alpha);
}
