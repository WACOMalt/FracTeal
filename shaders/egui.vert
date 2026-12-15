#version 450
layout(push_constant) uniform PC { vec2 screenSizePoints; } pc;
layout(location = 0) in vec2 inPos;
layout(location = 1) in vec2 inUv;
layout(location = 2) in vec4 inColor; // R8G8B8A8_UNORM, gamma space, premultiplied
layout(location = 0) out vec2 vUv;
layout(location = 1) out vec4 vColor;
void main() {
    vUv = inUv;
    vColor = inColor;
    gl_Position = vec4(2.0 * inPos / pc.screenSizePoints - 1.0, 0.0, 1.0);
}
