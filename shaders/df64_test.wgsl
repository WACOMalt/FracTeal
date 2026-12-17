// Self-test of df64.wgsl: row r of a 64 x 6 target holds the result of
// operation r on input pair x (see Renderer::df64_self_test).
// Prepended: df64.wgsl, after this file's Globals (only camLo is used).

@group(0) @binding(1) var<uniform> inputs: array<vec4<f32>, 64>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let x = i32(pos.x);
    let row = i32(pos.y);
    let v = inputs[x];
    let a = v.xy;
    let b = v.zw;
    var r = vec2<f32>(0.0);
    if (row == 0) {
        r = dfAdd(a, b);
    } else if (row == 1) {
        r = dfMul(a, b);
    } else if (row == 2) {
        r = dfDiv(a, b);
    } else if (row == 3) {
        r = dfSqrt(dfAbs(a));
    } else if (row == 4) {
        let p = d3Mul(D3(vec3<f32>(a.x), vec3<f32>(a.y)), D3(vec3<f32>(b.x), vec3<f32>(b.y)));
        r = d3Y(d3Add(p, D3(vec3<f32>(b.x), vec3<f32>(b.y))));
    } else {
        r = dfSub(dfSqr(a), b);
    }
    return vec4<f32>(r, 0.0, 1.0);
}
