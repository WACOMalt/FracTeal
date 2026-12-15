#version 450
// egui blends in gamma space: texture and vertex colours are multiplied as-is
// and written to a UNORM (non-sRGB) target.
layout(set = 0, binding = 0) uniform sampler2D tex;
layout(location = 0) in vec2 vUv;
layout(location = 1) in vec4 vColor;
layout(location = 0) out vec4 outColor;
void main() {
    outColor = vColor * texture(tex, vUv);
}
