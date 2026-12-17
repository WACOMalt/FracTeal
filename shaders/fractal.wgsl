// Distance-estimated ray marcher for 3D fractals (fragment shader, so it runs
// on WebGL2 too). Prepended at build time (see src/renderer.rs):
//   globals.wgsl, then `const FORMULA: i32 = N;` and `const JULIA: bool = B;`
//
// Interactive mode (state.y == 0): one deterministic sample per pixel, written
// to the low-resolution preview image.
// Still mode (state.y == 1): every fragment adds one jittered sample (sub-pixel
// AA, thin-lens depth of field, stochastic AO / shadows) to the running average:
// it reads the accumulation image and writes the new average to a scratch image,
// whose rows are then copied back. Only rows [target.z, target.w) are drawn per
// frame (scissor), so expensive frames are spread over several vsyncs.

@group(0) @binding(1) var accumTex: texture_2d<f32>;

const PI: f32 = 3.14159265358979;

const F_MANDELBULB: i32 = 0;
const F_MANDELBOX: i32 = 1;
const F_MENGER: i32 = 2;
const F_SIERPINSKI: i32 = 3;
const F_QUATJULIA: i32 = 4;
const F_HYBRID: i32 = 5;
const F_KLEINIAN: i32 = 6;

// Random state and the orbit trap filled by the last DE call.
var<private> seed: u32;
var<private> trap: vec4<f32>;

// ---------------------------------------------------------------- random

fn pcg() -> u32 {
    seed = seed * 747796405u + 2891336453u;
    let w = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
    return (w >> 22u) ^ w;
}

fn rnd() -> f32 {
    return f32(pcg()) * (1.0 / 4294967296.0);
}

fn cosineHemisphere(n: vec3<f32>) -> vec3<f32> {
    let u = rnd();
    let v = rnd();
    let r = sqrt(u);
    let a = 2.0 * PI * v;
    var t: vec3<f32>;
    if (abs(n.z) < 0.999) {
        t = normalize(cross(n, vec3<f32>(0.0, 0.0, 1.0)));
    } else {
        t = normalize(cross(n, vec3<f32>(1.0, 0.0, 0.0)));
    }
    let b = cross(n, t);
    return normalize(t * (r * cos(a)) + b * (r * sin(a)) + n * sqrt(max(0.0, 1.0 - u)));
}

fn diskSample() -> vec2<f32> {
    let r = sqrt(rnd());
    let a = 2.0 * PI * rnd();
    return r * vec2<f32>(cos(a), sin(a));
}

// ---------------------------------------------------------------- formulas
// Every formula returns a distance estimate and fills the orbit trap:
//   trap.x = min |z|^2, trap.y = min distance to trap point,
//   trap.z = escape iteration / iterations, trap.w = min |z.z| (plane trap)

fn rot(z: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(G.rot0.xyz, z), dot(G.rot1.xyz, z), dot(G.rot2.xyz, z));
}

fn updateTrap(z: vec3<f32>) {
    trap.x = min(trap.x, dot(z, z));
    trap.y = min(trap.y, length(z - G.trapPoint.xyz));
    trap.w = min(trap.w, abs(z.z));
}

fn juliaAdd() -> f32 {
    if (JULIA) {
        return 0.0;
    }
    return 1.0;
}

// z, dr in/out
struct ZD {
    z: vec3<f32>,
    dr: f32,
};

fn bulbStep(s: ZD, r: f32, c: vec3<f32>) -> ZD {
    let power = G.fr0.x;
    var theta = acos(clamp(s.z.z / r, -1.0, 1.0));
    var phi = atan2(s.z.y, s.z.x);
    let rp1 = pow(r, power - 1.0);
    var o: ZD;
    o.dr = rp1 * power * s.dr + juliaAdd();
    let zr = rp1 * r;
    theta = theta * power + G.phase.x;
    phi = phi * power + G.phase.y;
    let st = sin(theta);
    o.z = zr * vec3<f32>(st * cos(phi), st * sin(phi), cos(theta)) + c;
    return o;
}

fn boxStep(s: ZD, c: vec3<f32>) -> ZD {
    let fold = G.fr1.y;
    let minR2 = G.fr1.z;
    let fixR2 = G.fr1.w;
    let scale = G.fr1.x;
    var z = clamp(s.z, vec3<f32>(-fold), vec3<f32>(fold)) * 2.0 - s.z;
    var dr = s.dr;
    let r2 = dot(z, z);
    if (r2 < minR2) {
        let t = fixR2 / minR2;
        z *= t;
        dr *= t;
    } else if (r2 < fixR2) {
        let t = fixR2 / r2;
        z *= t;
        dr *= t;
    }
    z = rot(z);
    z = z * scale + c;
    dr = dr * abs(scale) + juliaAdd();
    return ZD(z, dr);
}

fn juliaOr(p: vec3<f32>) -> vec3<f32> {
    if (JULIA) {
        return G.juliaC.xyz;
    }
    return p;
}

fn deMandelbulb(p: vec3<f32>) -> f32 {
    var s = ZD(p, 1.0);
    let c = juliaOr(p);
    trap = vec4<f32>(1e10, 1e10, 1.0, 1e10);
    let iters = G.iparams.x;
    for (var i = 0; i < iters; i++) {
        let r = max(length(s.z), 1e-12);
        if (r > G.fr0.y) {
            trap.z = f32(i) / f32(iters);
            break;
        }
        s = bulbStep(s, r, c);
        updateTrap(s.z);
    }
    let r = length(s.z);
    return 0.5 * log(max(r, 1e-12)) * r / s.dr;
}

fn deMandelbox(p: vec3<f32>) -> f32 {
    var s = ZD(p, 1.0);
    let c = juliaOr(p);
    trap = vec4<f32>(1e10, 1e10, 1.0, 1e10);
    let iters = G.iparams.x;
    let bail2 = G.fr0.y * G.fr0.y;
    for (var i = 0; i < iters; i++) {
        s = boxStep(s, c);
        updateTrap(s.z);
        if (dot(s.z, s.z) > bail2) {
            trap.z = f32(i) / f32(iters);
            break;
        }
    }
    return length(s.z) / abs(s.dr);
}

fn deMenger(p: vec3<f32>) -> f32 {
    var z = p;
    let scale = G.fr2.x;
    let off = G.ifsOffset.xyz;
    trap = vec4<f32>(1e10, 1e10, 1.0, 1e10);
    let iters = G.iparams.x;
    var s = 1.0;
    for (var i = 0; i < iters; i++) {
        z = abs(z);
        if (z.x < z.y) {
            z = vec3<f32>(z.y, z.x, z.z);
        }
        if (z.x < z.z) {
            z = vec3<f32>(z.z, z.y, z.x);
        }
        if (z.y < z.z) {
            z = vec3<f32>(z.x, z.z, z.y);
        }
        z = rot(z);
        z = scale * z - off * (scale - 1.0);
        if (z.z < -0.5 * off.z * (scale - 1.0)) {
            z.z += off.z * (scale - 1.0);
        }
        s *= scale;
        updateTrap(z);
    }
    let d = abs(z) - vec3<f32>(1.0);
    let box = length(max(d, vec3<f32>(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
    return box / s;
}

fn deSierpinski(p: vec3<f32>) -> f32 {
    var z = p;
    let scale = G.fr2.x;
    let off = G.ifsOffset.xyz;
    trap = vec4<f32>(1e10, 1e10, 1.0, 1e10);
    let iters = G.iparams.x;
    var s = 1.0;
    for (var i = 0; i < iters; i++) {
        if (z.x + z.y < 0.0) {
            z = vec3<f32>(-z.y, -z.x, z.z);
        }
        if (z.x + z.z < 0.0) {
            z = vec3<f32>(-z.z, z.y, -z.x);
        }
        if (z.y + z.z < 0.0) {
            z = vec3<f32>(z.x, -z.z, -z.y);
        }
        z = rot(z);
        z = z * scale - off * (scale - 1.0);
        s *= scale;
        updateTrap(z);
    }
    // distance to a tetrahedron of the offset's size
    let tet = (max(max(-z.x - z.y - z.z, z.x + z.y - z.z), max(-z.x + z.y + z.z, z.x - z.y + z.z)) - off.x) * 0.57735;
    return tet / s;
}

fn qsqr(a: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(a.x * a.x - dot(a.yzw, a.yzw), 2.0 * a.x * a.yzw);
}

fn deQuatJulia(p: vec3<f32>) -> f32 {
    var z = vec4<f32>(p, G.fr2.w);
    let c = G.quatC;
    var md2 = 1.0;
    var mz2 = dot(z, z);
    trap = vec4<f32>(1e10, 1e10, 1.0, 1e10);
    let iters = G.iparams.x;
    let bail2 = max(G.fr0.y * G.fr0.y, 4.0);
    for (var i = 0; i < iters; i++) {
        md2 *= 4.0 * mz2;
        z = qsqr(z) + c;
        mz2 = dot(z, z);
        updateTrap(z.xyz);
        if (mz2 > bail2) {
            trap.z = f32(i) / f32(iters);
            break;
        }
    }
    return 0.25 * sqrt(mz2 / md2) * log(max(mz2, 1e-12));
}

fn deHybrid(p: vec3<f32>) -> f32 {
    // Mandelbulber-style hybrid: Mandelbox iterations interleaved with Mandelbulb.
    var s = ZD(p, 1.0);
    let c = juliaOr(p);
    let period = max(i32(G.phase.z + 0.5), 1) + 1;
    trap = vec4<f32>(1e10, 1e10, 1.0, 1e10);
    let iters = G.iparams.x;
    for (var i = 0; i < iters; i++) {
        let r = max(length(s.z), 1e-12);
        if (r > G.fr0.y) {
            trap.z = f32(i) / f32(iters);
            break;
        }
        if (i % period == 0) {
            s = boxStep(s, c);
        } else {
            s = bulbStep(s, r, c);
        }
        updateTrap(s.z);
    }
    let r = length(s.z);
    return 0.5 * log(max(r, 1e-12)) * r / abs(s.dr);
}

fn deKleinian(p0: vec3<f32>) -> f32 {
    var p = p0;
    let csize = G.ifsOffset.xyz;
    let size = G.fr2.x;
    var k = 1.0;
    trap = vec4<f32>(1e10, 1e10, 1.0, 1e10);
    let iters = G.iparams.x;
    for (var i = 0; i < iters; i++) {
        p = 2.0 * clamp(p, -csize, csize) - p;
        let r2 = dot(p, p);
        let f = max(size / r2, 1.0);
        p *= f;
        k *= f;
        p = rot(p);
        updateTrap(p);
    }
    let rxy = length(p.xy);
    return max(rxy - G.ifsOffset.w, abs(rxy * p.z) / max(length(p), 1e-12)) / k;
}

fn DE(p: vec3<f32>) -> f32 {
    if (FORMULA == F_MANDELBULB) {
        return deMandelbulb(p);
    }
    if (FORMULA == F_MANDELBOX) {
        return deMandelbox(p);
    }
    if (FORMULA == F_MENGER) {
        return deMenger(p);
    }
    if (FORMULA == F_SIERPINSKI) {
        return deSierpinski(p);
    }
    if (FORMULA == F_QUATJULIA) {
        return deQuatJulia(p);
    }
    if (FORMULA == F_HYBRID) {
        return deHybrid(p);
    }
    return deKleinian(p);
}

// ---------------------------------------------------------------- marching

struct Hit {
    hit: bool,
    t: f32,
    steps: i32,
    eps: f32,
};

// distOffset: distance already travelled by the ray (for reflections), so the
// hit threshold keeps following the pixel footprint.
fn march(ro: vec3<f32>, rd: vec3<f32>, distOffset: f32) -> Hit {
    var h = Hit(false, 0.0, 0, 1e-6);
    // ray / bounding sphere
    let R = G.fr2.y;
    let b = dot(ro, rd);
    let c = dot(ro, ro) - R * R;
    var disc = b * b - c;
    if (disc < 0.0) {
        return h;
    }
    disc = sqrt(disc);
    let t0 = max(-b - disc, 0.0);
    let t1 = min(-b + disc, G.fr2.z);
    if (t1 <= t0) {
        return h;
    }
    h.t = t0;
    let pixAng = G.fr0.z;
    let stepFactor = G.fr0.w;
    let maxSteps = G.iparams.y;
    var d = 1e10;
    for (h.steps = 0; h.steps < maxSteps; h.steps++) {
        d = DE(ro + rd * h.t);
        h.eps = max((distOffset + h.t) * pixAng, 1e-7);
        if (d < h.eps) {
            h.hit = true;
            return h;
        }
        h.t += d * stepFactor;
        if (h.t > t1) {
            return h;
        }
    }
    // ran out of steps: treat near misses as hits to avoid speckles in crevices
    h.hit = d < h.eps * 16.0;
    return h;
}

fn calcNormal(p: vec3<f32>, h: f32) -> vec3<f32> {
    let k = vec2<f32>(1.0, -1.0);
    return normalize(k.xyy * DE(p + k.xyy * h) +
                     k.yyx * DE(p + k.yyx * h) +
                     k.yxy * DE(p + k.yxy * h) +
                     k.xxx * DE(p + k.xxx * h));
}

fn softShadow(ro: vec3<f32>, rd: vec3<f32>, eps: f32, k: f32) -> f32 {
    var res = 1.0;
    var t = eps * 4.0;
    let tmax = G.fr2.y * 2.5;
    let maxSteps = max(G.iparams.y / 2, 32);
    for (var i = 0; i < maxSteps; i++) {
        let h = DE(ro + rd * t);
        if (h < eps * 0.25) {
            return 0.0;
        }
        res = min(res, k * h / t);
        t += max(h * G.fr0.w, eps * 0.5);
        if (t > tmax || res < 0.002) {
            break;
        }
    }
    return clamp(res, 0.0, 1.0);
}

// Classic 5-tap distance-field occlusion.
fn aoFast(p: vec3<f32>, n: vec3<f32>, radius: f32) -> f32 {
    var occ = 0.0;
    var w = 1.0;
    for (var i = 1; i <= 5; i++) {
        let h = radius * f32(i) / 5.0;
        let d = DE(p + n * h);
        occ += w * max(h - d, 0.0);
        w *= 0.6;
    }
    return clamp(1.0 - 1.6 * occ / radius, 0.0, 1.0);
}

// One stochastic hemisphere ray; averaged over many samples it converges to
// ray-traced ambient occlusion (Mandelbulber's "multi-ray AO").
fn aoRay(p: vec3<f32>, n: vec3<f32>, radius: f32, eps: f32) -> f32 {
    let d = cosineHemisphere(n);
    var t = eps * 3.0;
    for (var i = 0; i < 64; i++) {
        let h = DE(p + d * t);
        if (h < eps * 0.5) {
            return clamp(t / radius, 0.0, 1.0) * 0.6;
        }
        t += h * G.fr0.w;
        if (t > radius) {
            return 1.0;
        }
    }
    return 1.0;
}

// ---------------------------------------------------------------- shading

fn palette(t: f32) -> vec3<f32> {
    return G.palA.rgb + G.palB.rgb * cos(2.0 * PI * (G.palC.rgb * t + G.palD.rgb));
}

fn sky(rd: vec3<f32>) -> vec3<f32> {
    let h = rd.z;
    var c = mix(G.skyHorizon.rgb, G.skyTop.rgb, pow(clamp(h, 0.0, 1.0), 0.5));
    c = mix(c, G.skyHorizon.rgb * 0.35, clamp(-h * 1.5, 0.0, 1.0));
    let sd = dot(rd, G.sunDir.xyz);
    c += G.sunColor.rgb * 0.08 * pow(max(sd, 0.0), 24.0);
    c += G.sunColor.rgb * G.skyHorizon.w * smoothstep(G.skyTop.w - 0.00025, G.skyTop.w + 0.00025, sd);
    return c;
}

fn fogColor(rd: vec3<f32>) -> vec3<f32> {
    let sd = max(dot(rd, G.sunDir.xyz), 0.0);
    return G.fog.rgb + G.sunColor.rgb * 0.25 * pow(sd, 8.0);
}

fn surfaceColor(p: vec3<f32>, n: vec3<f32>, tr: vec4<f32>) -> vec3<f32> {
    let mode = G.iparams.z;
    var v: f32;
    if (mode == 0) {
        v = sqrt(tr.x);
    } else if (mode == 1) {
        v = tr.z;
    } else if (mode == 2) {
        v = sqrt(tr.w);
    } else if (mode == 3) {
        return mix(G.baseColor.rgb, n * 0.5 + 0.5, G.material.w);
    } else {
        v = length(p);
    }
    let pc = clamp(palette(v * G.material.y + G.material.z), vec3<f32>(0.0), vec3<f32>(1.0));
    return mix(G.baseColor.rgb, pc, G.material.w);
}

// ---------------------------------------------------------------- main

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let px = vec2<i32>(floor(frag.xy));

    let still = G.state.y == 1;
    let sampleIdx = G.state.x;
    let stochastic = still && sampleIdx > 0;

    seed = u32(px.x) * 1973u + u32(px.y) * 9277u + u32(G.iparams2.w) * 26699u + 1u;
    pcg();
    pcg();

    // ---- primary ray (with sub-pixel jitter and thin lens when accumulating)
    var jit = vec2<f32>(0.5);
    if (stochastic) {
        let jx = rnd();
        let jy = rnd();
        jit = vec2<f32>(jx, jy);
    }
    let ndc = (vec2<f32>(px) + jit) / vec2<f32>(G.target_.xy) * 2.0 - 1.0;
    let tanHalf = G.camPos.w;
    var rd = normalize(G.camFwd.xyz + G.camRight.xyz * (ndc.x * tanHalf * G.camRight.w) - G.camUp.xyz * (ndc.y * tanHalf));
    var ro = G.camPos.xyz;
    if (stochastic && G.camUp.w > 0.0) {
        let focus = G.camFwd.w;
        let fp = ro + rd * (focus / dot(rd, G.camFwd.xyz));
        let l = diskSample() * G.camUp.w;
        ro += G.camRight.xyz * l.x + G.camUp.xyz * l.y;
        rd = normalize(fp - ro);
    }

    var aoMode = G.iparams.w;
    if (aoMode == 2 && !stochastic) {
        aoMode = 1;
    }
    let shadowK = 1.0 / max(G.sunDir.w, 0.002);
    let bounces = G.iparams2.y;
    let maxSteps = G.iparams.y;

    var col = vec3<f32>(0.0);
    var thr = vec3<f32>(1.0);
    var dist = 0.0;

    for (var b = 0; b <= bounces; b++) {
        let m = march(ro, rd, dist);
        let t = m.t;
        let eps = m.eps;
        let g = f32(m.steps) / f32(maxSteps);
        let glowC = G.glow.rgb * G.glow.w * g * g;

        if (!m.hit) {
            col += thr * (sky(rd) + glowC);
            break;
        }

        let p = ro + rd * t;
        DE(p);
        let tr = trap;
        let n = calcNormal(p, eps * 0.5);
        let camDist = dist + t;
        let albedo = surfaceColor(p, n, tr);

        // sun with soft shadows; when accumulating, the sun direction is jittered
        // inside its disk so the averaged shadows become physically soft.
        var L = G.sunDir.xyz;
        if (stochastic) {
            let j = cosineHemisphere(L);
            L = normalize(mix(L, j, clamp(G.sunDir.w, 0.0, 0.5)));
        }
        let diff = max(dot(n, L), 0.0);
        var sh = 1.0;
        if (G.iparams2.x != 0 && diff > 0.0) {
            var k = shadowK;
            if (stochastic) {
                k = shadowK * 4.0;
            }
            sh = softShadow(p + n * eps * 2.0, L, eps, k);
        }

        var ao = 1.0;
        let aoRadius = G.baseColor.w * camDist;
        if (aoMode == 1) {
            ao = aoFast(p, n, aoRadius);
        } else if (aoMode == 2) {
            ao = aoRay(p + n * eps, n, aoRadius * 3.0, eps);
        }
        ao = mix(1.0, ao, G.ambient.w);

        let V = -rd;
        let H = normalize(L + V);
        let shin = G.headlight.w;
        let spec = pow(max(dot(n, H), 0.0), shin) * G.sunColor.w * diff;

        // camera headlight
        let Lh = normalize(G.camPos.xyz - p);
        let dh = max(dot(n, Lh), 0.0);
        let specH = pow(max(dot(n, normalize(Lh + V)), 0.0), shin) * G.sunColor.w;

        let emission = G.trapEmit.rgb * exp(-tr.y * G.trapEmit.w);

        var c = albedo * (G.sunColor.rgb * diff * sh + G.headlight.rgb * dh + G.ambient.rgb * ao)
              + G.sunColor.rgb * spec * sh + G.headlight.rgb * specH * 0.5
              + emission;

        // volumetric fog
        let fogAmt = 1.0 - exp(-camDist * G.fog.w);
        c = mix(c, fogColor(rd), fogAmt);
        c += glowC;

        let refl = G.material.x;
        var F = 0.0;
        if (refl > 0.0 && b < bounces) {
            let cosT = max(dot(n, V), 0.0);
            F = refl + (1.0 - refl) * pow(1.0 - cosT, 5.0);
            F *= (1.0 - fogAmt);
        }
        col += thr * c * (1.0 - F);
        thr *= F;
        if (max(thr.r, max(thr.g, thr.b)) < 0.01) {
            break;
        }

        ro = p + n * eps * 3.0;
        rd = reflect(rd, n);
        dist = camDist;
    }

    // NaN / inf guard (comparisons with NaN are false)
    if (!all(abs(col) < vec3<f32>(1e30))) {
        col = vec3<f32>(0.0);
    }
    col = min(col, vec3<f32>(64.0));

    if (stochastic) {
        let prev = textureLoad(accumTex, px, 0).rgb;
        col = prev + (col - prev) / f32(sampleIdx + 1);
    }
    return vec4<f32>(col, 1.0);
}
