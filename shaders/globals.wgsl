// Shared uniform block. Must match `GpuGlobals` in src/params.rs exactly
// (every member is 16 bytes, so the WGSL uniform layout equals std140).

struct Globals {
    camPos: vec4<f32>,      // xyz camera position, w = tan(fov/2)
    camRight: vec4<f32>,    // xyz, w = aspect (w/h)
    camUp: vec4<f32>,       // xyz, w = lens aperture radius
    camFwd: vec4<f32>,      // xyz, w = focus distance

    screen: vec4<i32>,      // xy = output size in px
    target_: vec4<i32>,     // xy = size of the image rendered this pass, z = first row, w = end row (exclusive)
    sizes: vec4<i32>,       // xy = preview image valid size, zw = still (accumulation) valid size
    state: vec4<i32>,       // x = sample index, y = mode (0 interactive -> preview, 1 still -> accum),
                            // z = accum rows that hold >= 1 sample, w = present from accum (0/1)

    iparams: vec4<i32>,     // x = iterations, y = max march steps, z = colour mode, w = AO mode (0 off, 1 fast, 2 ray traced)
    iparams2: vec4<i32>,    // x = shadows (0/1), y = reflection bounces, z = tonemapper, w = random seed

    fr0: vec4<f32>,         // x = power, y = bailout, z = detail (pixel angle / detail), w = step factor
    fr1: vec4<f32>,         // x = box scale, y = fold limit, z = min radius^2, w = fixed radius^2
    fr2: vec4<f32>,         // x = IFS scale, y = bounding radius, z = max distance, w = 4D slice (quaternion w)
    juliaC: vec4<f32>,      // xyz = julia constant
    ifsOffset: vec4<f32>,   // xyz = IFS offset / kleinian box size, w = kleinian thickness
    rot0: vec4<f32>,        // rows of the per-iteration rotation matrix
    rot1: vec4<f32>,
    rot2: vec4<f32>,
    quatC: vec4<f32>,       // quaternion julia constant
    phase: vec4<f32>,       // x = theta phase, y = phi phase (Mandelbulb), z = hybrid box iterations

    sunDir: vec4<f32>,      // xyz = direction to sun, w = shadow softness
    sunColor: vec4<f32>,    // rgb = colour*intensity, w = specular strength
    ambient: vec4<f32>,     // rgb = ambient (sky) light, w = AO strength
    headlight: vec4<f32>,   // rgb = camera light, w = shininess
    material: vec4<f32>,    // x = reflectivity, y = colour speed, z = colour offset, w = palette mix
    baseColor: vec4<f32>,   // rgb = base surface colour, w = AO radius (relative to distance)
    palA: vec4<f32>,        // cosine palette  a + b*cos(2pi(c*t+d))
    palB: vec4<f32>,
    palC: vec4<f32>,
    palD: vec4<f32>,
    fog: vec4<f32>,         // rgb = fog colour, w = density
    glow: vec4<f32>,        // rgb = glow colour, w = intensity
    skyTop: vec4<f32>,      // rgb = zenith colour, w = cos(sun disk radius)
    skyHorizon: vec4<f32>,  // rgb = horizon colour, w = sun disk intensity
    trapEmit: vec4<f32>,    // rgb = orbit-trap emission colour, w = falloff
    trapPoint: vec4<f32>,   // xyz = orbit trap point
    post: vec4<f32>,        // x = exposure, y = contrast, z = saturation, w = vignette
    post2: vec4<f32>,       // x = dither, y = gamma, z = debug T, w = debug mode (headless: 1 = march, 2 = DE at T)
    camLo: vec4<f32>,       // xyz = camera position - camPos.xyz (deep zoom), w = 1.0 (see df64.wgsl)
    deep: vec4<f32>,        // deep zoom, see fractal.wgsl: x = smallest hit threshold, y = hand-over factor,
                            // z = rotation on (0/1), w = whole-number Mandelbulb power or 0
};

@group(0) @binding(0) var<uniform> G: Globals;

// Full-screen triangle, no vertex buffer.
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
