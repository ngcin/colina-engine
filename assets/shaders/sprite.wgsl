struct Camera {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: Camera;

// One instance: the quad's centre, the two axis vectors of its global linear
// transform (x axis in xy, y axis in zw), its full size and its colour.
struct VertexInput {
    @location(0) center: vec2<f32>,
    @location(1) axes: vec4<f32>,
    @location(2) size: f32,
    @location(3) color: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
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
    // A corner c of the size x size quad lands at center + linear * c: the
    // placement the host pick hit-tests, so a rotated or scaled sprite is
    // drawn where it is clicked.
    let linear = mat2x2<f32>(input.axes.xy, input.axes.zw);
    let world = input.center + linear * (corner * input.size);
    out.clip_position = camera.view_proj * vec4<f32>(world, 0.0, 1.0);
    out.color = input.color;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return in.color;
}
