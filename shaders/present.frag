#version 450
#extension GL_GOOGLE_include_directive : require

// Upscales the HDR render (preview or accumulation image) to the screen and
// applies exposure, tone mapping, colour grading, vignette, gamma and dithering.

#include "globals.glsl"

layout(set = 0, binding = 1, rgba32f) uniform readonly image2D accumImg;
layout(set = 0, binding = 2, rgba16f) uniform readonly image2D previewImg;

layout(location = 0) out vec4 outColor;

vec3 loadAccum(ivec2 p, ivec2 size) { return imageLoad(accumImg, clamp(p, ivec2(0), size - 1)).rgb; }
vec3 loadPreview(ivec2 p, ivec2 size) { return imageLoad(previewImg, clamp(p, ivec2(0), size - 1)).rgb; }

vec3 sampleAccum(vec2 uv, ivec2 size) {
    vec2 p = uv * vec2(size) - 0.5;
    ivec2 i = ivec2(floor(p));
    vec2 f = p - vec2(i);
    vec3 a = mix(loadAccum(i, size), loadAccum(i + ivec2(1, 0), size), f.x);
    vec3 b = mix(loadAccum(i + ivec2(0, 1), size), loadAccum(i + ivec2(1, 1), size), f.x);
    return mix(a, b, f.y);
}

vec3 samplePreview(vec2 uv, ivec2 size) {
    vec2 p = uv * vec2(size) - 0.5;
    ivec2 i = ivec2(floor(p));
    vec2 f = p - vec2(i);
    vec3 a = mix(loadPreview(i, size), loadPreview(i + ivec2(1, 0), size), f.x);
    vec3 b = mix(loadPreview(i + ivec2(0, 1), size), loadPreview(i + ivec2(1, 1), size), f.x);
    return mix(a, b, f.y);
}

vec3 acesFitted(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 agxish(vec3 x) {
    // smooth filmic curve with gentle highlight desaturation
    vec3 y = x / (1.0 + x);
    float l = dot(y, vec3(0.2126, 0.7152, 0.0722));
    return mix(y, vec3(l), smoothstep(0.7, 1.0, l) * 0.5);
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

void main() {
    vec2 uv = gl_FragCoord.xy / vec2(screen.xy);
    vec3 hdr;
    ivec2 stillSize = sizes.zw;
    bool useAccum = state.w != 0 && (uv.y * float(stillSize.y) < float(state.z));
    if (useAccum) hdr = sampleAccum(uv, stillSize);
    else hdr = samplePreview(uv, sizes.xy);

    vec3 c = hdr * post.x;
    int tm = iparams2.z;
    if (tm == 0) c = acesFitted(c);
    else if (tm == 1) c = agxish(c);
    else if (tm == 2) c = c / (1.0 + c);
    else c = clamp(c, 0.0, 1.0);

    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = max(mix(vec3(l), c, post.z), 0.0);

    c = pow(c, vec3(1.0 / post2.y));
    c = clamp((c - 0.5) * post.y + 0.5, 0.0, 1.0);

    vec2 q = uv - 0.5;
    c *= 1.0 - post.w * dot(q, q) * 1.6;

    c += (hash12(gl_FragCoord.xy) - 0.5) * post2.x / 255.0;
    outColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}
