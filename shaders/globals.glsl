// Shared uniform block. Must match `GpuGlobals` in src/params.rs exactly
// (std140, every member is 16 bytes).

layout(set = 0, binding = 0, std140) uniform Globals {
    vec4 camPos;      // xyz camera position, w = tan(fov/2)
    vec4 camRight;    // xyz, w = aspect (w/h)
    vec4 camUp;       // xyz, w = lens aperture radius
    vec4 camFwd;      // xyz, w = focus distance

    ivec4 screen;     // xy = output (swapchain) size in px
    ivec4 target;     // xy = size of the image being rendered this pass, z = first row, w = end row (exclusive)
    ivec4 sizes;      // xy = preview image valid size, zw = still (accumulation) valid size
    ivec4 state;      // x = sample index, y = mode (0 interactive -> preview, 1 still -> accum),
                      // z = accum rows that hold >= 1 sample, w = present from accum (0/1)

    ivec4 iparams;    // x = iterations, y = max march steps, z = color mode, w = AO mode (0 off, 1 fast, 2 ray traced)
    ivec4 iparams2;   // x = shadows (0/1), y = reflection bounces, z = tonemapper, w = random seed

    vec4 fr0;         // x = power, y = bailout, z = detail (pixel angle / detail), w = step factor
    vec4 fr1;         // x = box scale, y = fold limit, z = min radius^2, w = fixed radius^2
    vec4 fr2;         // x = IFS scale, y = bounding radius, z = max distance, w = 4D slice (quaternion w)
    vec4 juliaC;      // xyz = julia constant
    vec4 ifsOffset;   // xyz = IFS offset / kleinian box size, w = kleinian thickness
    vec4 rot0;        // rows of the per-iteration rotation matrix
    vec4 rot1;
    vec4 rot2;
    vec4 quatC;       // quaternion julia constant
    vec4 phase;       // x = theta phase, y = phi phase (Mandelbulb), z = hybrid box iterations

    vec4 sunDir;      // xyz = direction to sun, w = shadow softness
    vec4 sunColor;    // rgb = colour*intensity, w = specular strength
    vec4 ambient;     // rgb = ambient (sky) light, w = AO strength
    vec4 headlight;   // rgb = camera light, w = shininess
    vec4 material;    // x = reflectivity, y = colour speed, z = colour offset, w = palette mix
    vec4 baseColor;   // rgb = base surface colour, w = AO radius (relative to distance)
    vec4 palA;        // cosine palette  a + b*cos(2pi(c*t+d))
    vec4 palB;
    vec4 palC;
    vec4 palD;
    vec4 fog;         // rgb = fog colour, w = density
    vec4 glow;        // rgb = glow colour, w = intensity
    vec4 skyTop;      // rgb = zenith colour, w = cos(sun disk radius)
    vec4 skyHorizon;  // rgb = horizon colour, w = sun disk intensity
    vec4 trapEmit;    // rgb = orbit-trap emission colour, w = falloff
    vec4 trapPoint;   // xyz = orbit trap point
    vec4 post;        // x = exposure, y = contrast, z = saturation, w = vignette
    vec4 post2;       // x = dither, y = gamma, zw = unused
};
