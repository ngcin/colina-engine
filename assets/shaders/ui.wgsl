// The UI pass: one instance is a screen-space quad in surface pixels. It
// samples one texture between a fill colour and a border, and it is cut to a
// clip rectangle and (for a rounded one) to its rounded box. The vertex stage
// reads no vertex buffer: the six corners of a quad come from vertex_index.

struct Screen {
    size: vec2<f32>,
    // Padding to the 16-byte uniform stride.
    _pad: vec2<f32>,
};

@group(0) @binding(0)
var<uniform> screen: Screen;

@group(1) @binding(0)
var ui_texture: texture_2d<f32>;
@group(1) @binding(1)
var ui_sampler: sampler;

// One instance: the quad on the surface (x0, y0, x1, y1), the texture
// rectangle (top-left uv.xy, bottom-right uv.zw), the fill and border
// colours, the clip rectangle, and the corner radius with the border width
// (a negative radius draws no rounded mask).
struct VertexInput {
    @location(0) rect: vec4<f32>,
    @location(1) uv: vec4<f32>,
    @location(2) fill: vec4<f32>,
    @location(3) border: vec4<f32>,
    @location(4) clip: vec4<f32>,
    @location(5) params: vec4<f32>,
};

struct VertexOutput {
    // In the vertex stage the clip position; in the fragment stage the
    // framebuffer position in pixels (top-left origin), which the masks need.
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) fill: vec4<f32>,
    @location(2) border: vec4<f32>,
    @location(3) clip: vec4<f32>,
    @location(4) rect: vec4<f32>,
    @location(5) params: vec2<f32>,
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
fn vs_main(@builtin(vertex_index) vi: u32, input: VertexInput) -> VertexOutput {
    let corner = CORNERS[vi];
    let unit = corner + vec2<f32>(0.5, 0.5);
    let pixel = vec2<f32>(
        mix(input.rect.x, input.rect.z, unit.x),
        mix(input.rect.y, input.rect.w, unit.y),
    );
    var out: VertexOutput;
    // Surface pixels (top-left origin, y down) to clip space.
    out.position = vec4<f32>(
        pixel.x / screen.size.x * 2.0 - 1.0,
        1.0 - pixel.y / screen.size.y * 2.0,
        0.0,
        1.0,
    );
    out.uv = input.uv.xy + unit * (input.uv.zw - input.uv.xy);
    out.fill = input.fill;
    out.border = input.border;
    out.clip = input.clip;
    out.rect = input.rect;
    out.params = input.params.xy;
    return out;
}

// Signed distance to a rounded box centred on `center` with the given half
// size: negative inside, positive outside.
fn rounded_box_distance(pixel: vec2<f32>, center: vec2<f32>, half: vec2<f32>, radius: f32) -> f32 {
    let p = abs(pixel - center) - (half - vec2<f32>(radius, radius));
    return length(max(p, vec2<f32>(0.0, 0.0))) + min(max(p.x, p.y), 0.0) - radius;
}

// The quad's colour at one fragment. Pixels outside the clip rectangle are
// dropped; a rounded quad keeps only its rounded box, split into the fill
// inside the inner edge and the border ring between the edges.
fn ui_color(in: VertexOutput, pixel: vec2<f32>) -> vec4<f32> {
    let clip = in.clip;
    if (pixel.x < clip.x || pixel.y < clip.y || pixel.x > clip.z || pixel.y > clip.w) {
        discard;
    }
    let sampled = textureSample(ui_texture, ui_sampler, in.uv);
    if (in.params.x < 0.0) {
        // No rounded mask: the whole rectangle is the fill (glyphs and plain
        // images).
        return sampled * in.fill;
    }
    let center = (in.rect.xy + in.rect.zw) * 0.5;
    let half = (in.rect.zw - in.rect.xy) * 0.5;
    // Both the radius and the border width are clamped to half the short
    // side, so a hostile style cannot invert the masks.
    let limit = min(half.x, half.y);
    let radius = clamp(in.params.x, 0.0, limit);
    let border = clamp(in.params.y, 0.0, limit);
    let distance = rounded_box_distance(pixel, center, half, radius);
    // One pixel of anti-aliasing at each edge.
    let outer = 1.0 - smoothstep(0.0, 1.0, distance);
    let inner = 1.0 - smoothstep(0.0, 1.0, distance + border);
    let border_mask = max(outer - inner, 0.0);
    let fill_mask = inner;
    let fill_color = sampled * in.fill;
    // Straight alpha: the masks scale coverage (alpha), not the colour, or
    // the blend would multiply by the mask twice and darken every edge.
    return vec4<f32>(
        fill_color.rgb * fill_mask + in.border.rgb * border_mask,
        fill_color.a * fill_mask + in.border.a * border_mask,
    );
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
    return ui_color(in, in.position.xy);
}

@fragment
fn fs_main_srgb(in: VertexOutput) -> @location(0) vec4<f32> {
    let color = ui_color(in, in.position.xy);
    return vec4<f32>(encode_srgb(color.rgb), color.a);
}
