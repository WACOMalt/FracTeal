// Upscales the HDR render (preview or accumulation image) to the screen and
// applies exposure, tone mapping, colour grading, vignette, gamma and dithering.
// Prepended: globals.wgsl and `const SRGB_TARGET: bool = B;` (true when the
// output format is sRGB, so the hardware applies the encoding).

@group(0) @binding(1) var accumTex: texture_2d<f32>;
@group(0) @binding(2) var previewTex: texture_2d<f32>;

fn loadAccum(p: vec2<i32>, size: vec2<i32>) -> vec3<f32> {
    return textureLoad(accumTex, clamp(p, vec2<i32>(0), size - 1), 0).rgb;
}

fn loadPreview(p: vec2<i32>, size: vec2<i32>) -> vec3<f32> {
    return textureLoad(previewTex, clamp(p, vec2<i32>(0), size - 1), 0).rgb;
}

fn sampleAccum(uv: vec2<f32>, size: vec2<i32>) -> vec3<f32> {
    let p = uv * vec2<f32>(size) - 0.5;
    let i = vec2<i32>(floor(p));
    let f = p - vec2<f32>(i);
    let a = mix(loadAccum(i, size), loadAccum(i + vec2<i32>(1, 0), size), f.x);
    let b = mix(loadAccum(i + vec2<i32>(0, 1), size), loadAccum(i + vec2<i32>(1, 1), size), f.x);
    return mix(a, b, f.y);
}

fn samplePreview(uv: vec2<f32>, size: vec2<i32>) -> vec3<f32> {
    let p = uv * vec2<f32>(size) - 0.5;
    let i = vec2<i32>(floor(p));
    let f = p - vec2<f32>(i);
    let a = mix(loadPreview(i, size), loadPreview(i + vec2<i32>(1, 0), size), f.x);
    let b = mix(loadPreview(i + vec2<i32>(0, 1), size), loadPreview(i + vec2<i32>(1, 1), size), f.x);
    return mix(a, b, f.y);
}

fn acesFitted(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn agxish(x: vec3<f32>) -> vec3<f32> {
    // smooth filmic curve with gentle highlight desaturation
    let y = x / (1.0 + x);
    let l = dot(y, vec3<f32>(0.2126, 0.7152, 0.0722));
    return mix(y, vec3<f32>(l), smoothstep(0.7, 1.0, l) * 0.5);
}

fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn srgbToLinear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = frag.xy / vec2<f32>(G.screen.xy);
    var hdr: vec3<f32>;
    let stillSize = G.sizes.zw;
    let useAccum = G.state.w != 0 && (uv.y * f32(stillSize.y) < f32(G.state.z));
    if (useAccum) {
        hdr = sampleAccum(uv, stillSize);
    } else {
        hdr = samplePreview(uv, G.sizes.xy);
    }

    var c = hdr * G.post.x;
    let tm = G.iparams2.z;
    if (tm == 0) {
        c = acesFitted(c);
    } else if (tm == 1) {
        c = agxish(c);
    } else if (tm == 2) {
        c = c / (1.0 + c);
    } else {
        c = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    c = max(mix(vec3<f32>(l), c, G.post.z), vec3<f32>(0.0));

    c = pow(c, vec3<f32>(1.0 / G.post2.y));
    c = clamp((c - 0.5) * G.post.y + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));

    let q = uv - 0.5;
    c *= 1.0 - G.post.w * dot(q, q) * 1.6;

    c += (hash12(frag.xy) - 0.5) * G.post2.x / 255.0;
    c = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    if (SRGB_TARGET) {
        c = srgbToLinear(c);
    }
    return vec4<f32>(c, 1.0);
}
