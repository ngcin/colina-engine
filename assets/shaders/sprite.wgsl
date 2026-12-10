struct Camera {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: Camera;

@group(1) @binding(0)
var sprite_texture: texture_2d<f32>;
@group(1) @binding(1)
var sprite_sampler: sampler;

// One instance: the quad's centre, the two axis vectors of its global linear
// transform (x axis in xy, y axis in zw), its full width and height, its
// linear tint and the texture rectangle it samples.
struct VertexInput {
    @location(0) center: vec2<f32>,
    @location(1) axes: vec4<f32>,
    @location(2) size: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) uv: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>,
};

const CORNERS = array<vec2<f32>, 6>(
    vec2<f32>(-0.5, -0.5),
    vec2<f32>(0.5, -0.5),
    vec2<f32>(-0.5, 0.5),
    vec2<f32>(-0.5, 0.5),
    vec2<f32>(0.5, -0.5),
    vec2<f32>(0.5, 0.5),
);

@vertex
fn vs_main(input: VertexInput, @builtin(vertex_index) vi: u32) -> VertexOutput {
    var out: VertexOutput;
    let corner = CORNERS[vi];
    // A corner c of the size quad lands at center + linear * c: the
    // placement the host pick hit-tests, so a rotated, scaled or non-square
    // sprite is drawn where it is clicked.
    let linear = mat2x2<f32>(input.axes.xy, input.axes.zw);
    let world = input.center + linear * (corner * input.size);
    out.clip_position = camera.view_proj * vec4<f32>(world, 0.0, 1.0);
    out.color = input.color;
    // The top-left corner samples uv.xy and the bottom-right uv.zw; textures
    // use the same y-down origin as the world.
    let local_uv = corner + vec2<f32>(0.5, 0.5);
    out.uv = input.uv.xy + local_uv * (input.uv.zw - input.uv.xy);
    return out;
}

// sRGB transfer function: for a non-sRGB target (the capture texture) the
// fragment encodes itself so the stored bytes are display values; an sRGB
// target lets the hardware do the same conversion from linear output.
fn encode_srgb(color: vec3<f32>) -> vec3<f32> {
    let low = color * 12.92;
    let high = 1.055 * pow(max(color, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(high, low, color <= vec3<f32>(0.0031308));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(sprite_texture, sprite_sampler, in.uv) * in.color;
}

@fragment
fn fs_main_srgb(in: VertexOutput) -> @location(0) vec4<f32> {
    let sampled = textureSample(sprite_texture, sprite_sampler, in.uv) * in.color;
    // A non-sRGB target (the capture attachment) gets display-encoded bytes,
    // so the hardware blends them in gamma space; an sRGB target blends
    // linear values instead. Semi-transparent sprites therefore differ
    // between the two paths, an offset the opaque golden captures never show.
    return vec4<f32>(encode_srgb(sampled.rgb), sampled.a);
}
