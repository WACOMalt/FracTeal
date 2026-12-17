// Distance-estimated ray marcher for 3D fractals (fragment shader, so it runs
// on WebGL2 too). Prepended at build time (see src/renderer.rs):
//   globals.wgsl, df64.wgsl, then `const FORMULA: i32 = N;`,
//   `const JULIA: bool = B;` and `const DEEP: bool = B;`
//
// Deep zoom (DEEP = true): positions in this shader are relative to the
// camera (the camera is at 0), so they stay small and precise in f32. The
// distance estimators add the double-float camera position (camPos + camLo)
// and run their first iterations in double-float, until the derivative is
// large enough that f32 rounding no longer shows; the rest runs in f32.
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
// Deep zoom: the distance accuracy the next DE call needs (the hit threshold).
var<private> deEps: f32;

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

// complex number b^n for a whole n >= 1
fn cPow(b: vec2<f32>, n: i32) -> vec2<f32> {
    var r = b;
    var base = b;
    var e = n;
    var first = true;
    loop {
        if ((e & 1) != 0) {
            if (first) {
                r = base;
                first = false;
            } else {
                r = vec2<f32>(r.x * base.x - r.y * base.y, r.x * base.y + r.y * base.x);
            }
        }
        e = e >> 1u;
        if (e == 0) {
            break;
        }
        base = vec2<f32>(base.x * base.x - base.y * base.y, 2.0 * base.x * base.y);
    }
    return r;
}

fn cRot(a: vec2<f32>, ang: f32) -> vec2<f32> {
    if (ang == 0.0) {
        return a;
    }
    let c = cos(ang);
    let s = sin(ang);
    return vec2<f32>(a.x * c - a.y * s, a.x * s + a.y * c);
}

// z^n of the Mandelbulb for a whole power n, without trigonometry (GPU
// acos / atan2 / sin / cos are too inexact for deep zooms): with
// rho = |z.xy|, (z.z + i rho)^n = r^n e^(i n theta) and
// ((x + i y) / rho)^n = e^(i n phi).
fn bulbPowF(z: vec3<f32>, n: i32) -> vec3<f32> {
    let rho = length(z.xy);
    let a = cRot(cPow(vec2<f32>(z.z, rho), n), G.phase.x);
    var b = vec2<f32>(1.0, 0.0);
    if (rho > 0.0) {
        b = cPow(z.xy / rho, n);
    }
    b = cRot(b, G.phase.y);
    return vec3<f32>(a.y * b.x, a.y * b.y, a.x);
}

fn bulbStep(s: ZD, r: f32, c: vec3<f32>) -> ZD {
    let power = G.fr0.x;
    if (G.deep.w >= 2.0) {
        let dr = pow(r, power - 1.0) * power * s.dr + juliaAdd();
        return ZD(bulbPowF(s.z, i32(G.deep.w)) + c, dr);
    }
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
    trap = vec4<f32>(1e10, 1e10, 1.0, 1e10);
    return bulbTail(ZD(p, 1.0), juliaOr(p), 0);
}

// iterations i0.. of the Mandelbulb in f32, then the distance
fn bulbTail(s0: ZD, c: vec3<f32>, i0: i32) -> f32 {
    var s = s0;
    let iters = G.iparams.x;
    for (var i = i0; i < iters; i++) {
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
    trap = vec4<f32>(1e10, 1e10, 1.0, 1e10);
    return boxTail(ZD(p, 1.0), juliaOr(p), 0);
}

fn boxTail(s0: ZD, c: vec3<f32>, i0: i32) -> f32 {
    var s = s0;
    let iters = G.iparams.x;
    let bail2 = G.fr0.y * G.fr0.y;
    for (var i = i0; i < iters; i++) {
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
    trap = vec4<f32>(1e10, 1e10, 1.0, 1e10);
    return mengerTail(p, 1.0, 0);
}

fn mengerTail(z0: vec3<f32>, s0: f32, i0: i32) -> f32 {
    var z = z0;
    let scale = G.fr2.x;
    let off = G.ifsOffset.xyz;
    let iters = G.iparams.x;
    var s = s0;
    for (var i = i0; i < iters; i++) {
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
    trap = vec4<f32>(1e10, 1e10, 1.0, 1e10);
    return sierpinskiTail(p, 1.0, 0);
}

fn sierpinskiTail(z0: vec3<f32>, s0: f32, i0: i32) -> f32 {
    var z = z0;
    let scale = G.fr2.x;
    let off = G.ifsOffset.xyz;
    let iters = G.iparams.x;
    var s = s0;
    for (var i = i0; i < iters; i++) {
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
    let z = vec4<f32>(p, G.fr2.w);
    trap = vec4<f32>(1e10, 1e10, 1.0, 1e10);
    return quatTail(z, 1.0, dot(z, z), 0);
}

fn quatTail(z0: vec4<f32>, md0: f32, mz0: f32, i0: i32) -> f32 {
    var z = z0;
    let c = G.quatC;
    var md2 = md0;
    var mz2 = mz0;
    let iters = G.iparams.x;
    let bail2 = max(G.fr0.y * G.fr0.y, 4.0);
    for (var i = i0; i < iters; i++) {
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
    trap = vec4<f32>(1e10, 1e10, 1.0, 1e10);
    return hybridTail(ZD(p, 1.0), juliaOr(p), 0);
}

fn hybridPeriod() -> i32 {
    return max(i32(G.phase.z + 0.5), 1) + 1;
}

fn hybridTail(s0: ZD, c: vec3<f32>, i0: i32) -> f32 {
    var s = s0;
    let period = hybridPeriod();
    let iters = G.iparams.x;
    for (var i = i0; i < iters; i++) {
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
    trap = vec4<f32>(1e10, 1e10, 1.0, 1e10);
    return kleinianTail(p0, 1.0, 0);
}

fn kleinianTail(p0: vec3<f32>, k0: f32, i0: i32) -> f32 {
    var p = p0;
    let csize = G.ifsOffset.xyz;
    let size = G.fr2.x;
    var k = k0;
    let iters = G.iparams.x;
    for (var i = i0; i < iters; i++) {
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
    if (DEEP) {
        return deDeep(p);
    }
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

// ---------------------------------------------------------------- deep zoom
// Double-float versions of the first iterations (see the top of this file).
// G.deep: x = smallest hit threshold, y = hand-over factor (f32 rounding
// error relative to |z|, with a safety margin), z = 1 when the per-iteration
// rotation is not the identity, w = Mandelbulb power if it is a whole number
// (else 0: the Mandelbulb steps then stay in f32).

// True when f32 rounding of z (size r) is small enough at this derivative.
fn fineEnough(r: f32, dr: f32) -> bool {
    return r * G.deep.y < abs(dr) * deEps;
}

// camera position + q, in double-float
fn camD3(q: vec3<f32>) -> D3 {
    return d3AddF(D3(G.camPos.xyz, G.camLo.xyz), q);
}

fn rotD(z: D3) -> D3 {
    if (G.deep.z == 0.0) {
        return z;
    }
    return d3(d3DotF(z, G.rot0.xyz), d3DotF(z, G.rot1.xyz), d3DotF(z, G.rot2.xyz));
}

// off * (scale - 1) for the IFS formulas, exact in df64 (in f32 it is
// rounded, and the same error is added on every iteration)
fn ifsShift() -> D3 {
    let sm1 = twoSum(G.fr2.x, -1.0);
    return d3MulF(D3(vec3<f32>(sm1.x), vec3<f32>(sm1.y)), G.ifsOffset.xyz);
}

fn addC(z: D3, cd: D3) -> D3 {
    if (JULIA) {
        return d3AddF(z, G.juliaC.xyz);
    }
    return d3Add(z, cd);
}

fn d3Greater(a: D3, b: vec3<f32>) -> vec3<bool> {
    return (a.h > b) | ((a.h == b) & (a.l > vec3<f32>(0.0)));
}

fn d3Less(a: D3, b: vec3<f32>) -> vec3<bool> {
    return (a.h < b) | ((a.h == b) & (a.l < vec3<f32>(0.0)));
}

// 2 * clamp(z, -lim, lim) - z
fn d3Fold(z: D3, lim: vec3<f32>) -> D3 {
    let up = d3Greater(z, lim);
    let dn = d3Less(z, -lim);
    let m = select(vec3<f32>(0.0), 2.0 * lim, up) - select(vec3<f32>(0.0), 2.0 * lim, dn);
    let f = d3AddF(d3Neg(z), m);
    let sel = up | dn;
    return D3(select(z.h, f.h, sel), select(z.l, f.l, sel));
}

struct CD {
    re: vec2<f32>,
    im: vec2<f32>,
};

fn cdMul(a: CD, b: CD) -> CD {
    return CD(dfSub(dfMul(a.re, b.re), dfMul(a.im, b.im)), dfAdd(dfMul(a.re, b.im), dfMul(a.im, b.re)));
}

fn cdSqr(a: CD) -> CD {
    return CD(dfSub(dfSqr(a.re), dfSqr(a.im)), dfMulF(dfMul(a.re, a.im), 2.0));
}

fn cdPow(b: CD, n: i32) -> CD {
    var r = b;
    var base = b;
    var e = n;
    var first = true;
    loop {
        if ((e & 1) != 0) {
            if (first) {
                r = base;
                first = false;
            } else {
                r = cdMul(r, base);
            }
        }
        e = e >> 1u;
        if (e == 0) {
            break;
        }
        base = cdSqr(base);
    }
    return r;
}

fn cdRot(a: CD, ang: f32) -> CD {
    if (ang == 0.0) {
        return a;
    }
    let c = cos(ang);
    let s = sin(ang);
    return CD(dfSub(dfMulF(a.re, c), dfMulF(a.im, s)), dfAdd(dfMulF(a.re, s), dfMulF(a.im, c)));
}

// z^n of the Mandelbulb without trigonometry: with rho = |z.xy|,
// (z.z + i rho)^n = r^n e^(i n theta) and ((x + i y) / rho)^n = e^(i n phi).
fn bulbPowD(z: D3, n: i32) -> D3 {
    let x = d3X(z);
    let y = d3Y(z);
    let rho = dfSqrt(dfAdd(dfSqr(x), dfSqr(y)));
    let a = cdRot(cdPow(CD(d3Z(z), rho), n), G.phase.x);
    var b = CD(df(1.0), df(0.0));
    if (rho.x > 0.0) {
        let inv = dfDiv(df(1.0), rho);
        b = cdPow(CD(dfMul(x, inv), dfMul(y, inv)), n);
    }
    b = cdRot(b, G.phase.y);
    return d3(dfMul(a.im, b.re), dfMul(a.im, b.im), a.re);
}

struct ZDD {
    z: D3,
    dr: f32,
};

fn bulbStepD(s: ZDD, r: f32, cd: D3, n: i32) -> ZDD {
    let dr = pow(r, G.fr0.x - 1.0) * G.fr0.x * s.dr + juliaAdd();
    return ZDD(addC(bulbPowD(s.z, n), cd), dr);
}

fn boxStepD(s: ZDD, cd: D3) -> ZDD {
    let minR2 = G.fr1.z;
    let fixR2 = G.fr1.w;
    let scale = G.fr1.x;
    var z = d3Fold(s.z, vec3<f32>(G.fr1.y));
    var dr = s.dr;
    let r2 = d3Dot(z, z);
    if (r2.x < minR2) {
        let t = fixR2 / minR2;
        z = d3MulF(z, vec3<f32>(t));
        dr *= t;
    } else if (r2.x < fixR2) {
        let t = dfDiv(df(fixR2), r2);
        z = d3Scale(z, t);
        dr *= t.x;
    }
    z = rotD(z);
    z = addC(d3MulF(z, vec3<f32>(scale)), cd);
    dr = dr * abs(scale) + juliaAdd();
    return ZDD(z, dr);
}

fn deBulbDeep(q: vec3<f32>) -> f32 {
    var s = ZDD(camD3(q), 1.0);
    let cd = s.z;
    let c = juliaOr(d3F(cd));
    let cr = length(c);
    let n = i32(G.deep.w);
    let iters = G.iparams.x;
    var i = 0;
    loop {
        if (i >= iters || n < 2) {
            break;
        }
        let r = max(length(s.z.h), 1e-12);
        if (r > G.fr0.y || fineEnough(max(r, cr), s.dr)) {
            break;
        }
        s = bulbStepD(s, r, cd, n);
        updateTrap(s.z.h);
        i++;
    }
    return bulbTail(ZD(d3F(s.z), s.dr), c, i);
}

fn deBoxDeep(q: vec3<f32>) -> f32 {
    var s = ZDD(camD3(q), 1.0);
    let cd = s.z;
    let c = juliaOr(d3F(cd));
    let cr = length(c);
    let iters = G.iparams.x;
    let bail2 = G.fr0.y * G.fr0.y;
    var i = 0;
    loop {
        if (i >= iters || fineEnough(max(length(s.z.h), cr), s.dr)) {
            break;
        }
        s = boxStepD(s, cd);
        updateTrap(s.z.h);
        if (dot(s.z.h, s.z.h) > bail2) {
            trap.z = f32(i) / f32(iters);
            return length(s.z.h) / abs(s.dr);
        }
        i++;
    }
    return boxTail(ZD(d3F(s.z), s.dr), c, i);
}

fn deHybridDeep(q: vec3<f32>) -> f32 {
    var s = ZDD(camD3(q), 1.0);
    let cd = s.z;
    let c = juliaOr(d3F(cd));
    let cr = length(c);
    let n = i32(G.deep.w);
    let period = hybridPeriod();
    let iters = G.iparams.x;
    var i = 0;
    loop {
        if (i >= iters) {
            break;
        }
        let r = max(length(s.z.h), 1e-12);
        if (r > G.fr0.y || fineEnough(max(r, cr), s.dr)) {
            break;
        }
        if (i % period == 0) {
            s = boxStepD(s, cd);
        } else {
            if (n < 2) {
                break;
            }
            s = bulbStepD(s, r, cd, n);
        }
        updateTrap(s.z.h);
        i++;
    }
    return hybridTail(ZD(d3F(s.z), s.dr), c, i);
}

fn deMengerDeep(q: vec3<f32>) -> f32 {
    var z = camD3(q);
    let scale = G.fr2.x;
    let shift = ifsShift();
    let iters = G.iparams.x;
    var s = 1.0;
    var i = 0;
    loop {
        if (i >= iters || fineEnough(length(z.h), s)) {
            break;
        }
        let neg = d3Less(z, vec3<f32>(0.0));
        z = D3(select(z.h, -z.h, neg), select(z.l, -z.l, neg));
        if (dfLess(d3X(z), d3Y(z))) {
            z = D3(z.h.yxz, z.l.yxz);
        }
        if (dfLess(d3X(z), d3Z(z))) {
            z = D3(z.h.zyx, z.l.zyx);
        }
        if (dfLess(d3Y(z), d3Z(z))) {
            z = D3(z.h.xzy, z.l.xzy);
        }
        z = rotD(z);
        z = d3Sub(d3MulF(z, vec3<f32>(scale)), shift);
        if (dfLess(d3Z(z), -0.5 * d3Z(shift))) {
            z = d3Add(z, D3(vec3<f32>(0.0, 0.0, shift.h.z), vec3<f32>(0.0, 0.0, shift.l.z)));
        }
        s *= scale;
        updateTrap(z.h);
        i++;
    }
    return mengerTail(d3F(z), s, i);
}

fn deSierpinskiDeep(q: vec3<f32>) -> f32 {
    var z = camD3(q);
    let scale = G.fr2.x;
    let shift = ifsShift();
    let iters = G.iparams.x;
    var s = 1.0;
    var i = 0;
    loop {
        if (i >= iters || fineEnough(length(z.h), s)) {
            break;
        }
        if (dfAdd(d3X(z), d3Y(z)).x < 0.0) {
            z = D3(vec3<f32>(-z.h.y, -z.h.x, z.h.z), vec3<f32>(-z.l.y, -z.l.x, z.l.z));
        }
        if (dfAdd(d3X(z), d3Z(z)).x < 0.0) {
            z = D3(vec3<f32>(-z.h.z, z.h.y, -z.h.x), vec3<f32>(-z.l.z, z.l.y, -z.l.x));
        }
        if (dfAdd(d3Y(z), d3Z(z)).x < 0.0) {
            z = D3(vec3<f32>(z.h.x, -z.h.z, -z.h.y), vec3<f32>(z.l.x, -z.l.z, -z.l.y));
        }
        z = rotD(z);
        z = d3Sub(d3MulF(z, vec3<f32>(scale)), shift);
        s *= scale;
        updateTrap(z.h);
        i++;
    }
    return sierpinskiTail(d3F(z), s, i);
}

fn deQuatJuliaDeep(q: vec3<f32>) -> f32 {
    let p = camD3(q);
    var a = d3X(p);
    var v = D3(vec3<f32>(p.h.y, p.h.z, G.fr2.w), vec3<f32>(p.l.y, p.l.z, 0.0));
    let c = G.quatC;
    let cr = length(c);
    var md2 = 1.0;
    var z = vec4<f32>(a.x, v.h);
    var mz2 = dot(z, z);
    let iters = G.iparams.x;
    let bail2 = max(G.fr0.y * G.fr0.y, 4.0);
    var i = 0;
    loop {
        if (i >= iters || fineEnough(max(sqrt(mz2), cr), sqrt(md2))) {
            break;
        }
        md2 *= 4.0 * mz2;
        let an = dfAddF(dfSub(dfSqr(a), d3Dot(v, v)), c.x);
        v = d3AddF(d3Scale(v, dfMulF(a, 2.0)), c.yzw);
        a = an;
        z = vec4<f32>(a.x, v.h);
        mz2 = dot(z, z);
        updateTrap(z.xyz);
        if (mz2 > bail2) {
            trap.z = f32(i) / f32(iters);
            return 0.25 * sqrt(mz2 / md2) * log(max(mz2, 1e-12));
        }
        i++;
    }
    return quatTail(vec4<f32>(a.x + a.y, d3F(v)), md2, mz2, i);
}

fn deKleinianDeep(q: vec3<f32>) -> f32 {
    var p = camD3(q);
    let csize = G.ifsOffset.xyz;
    let size = G.fr2.x;
    var k = 1.0;
    let iters = G.iparams.x;
    var i = 0;
    loop {
        if (i >= iters || fineEnough(length(p.h), k)) {
            break;
        }
        p = d3Fold(p, csize);
        let f = dfDiv(df(size), d3Dot(p, p));
        if (f.x > 1.0) {
            p = d3Scale(p, f);
            k *= f.x;
        }
        p = rotD(p);
        updateTrap(p.h);
        i++;
    }
    return kleinianTail(d3F(p), k, i);
}

fn deDeep(q: vec3<f32>) -> f32 {
    trap = vec4<f32>(1e10, 1e10, 1.0, 1e10);
    if (FORMULA == F_MANDELBULB) {
        return deBulbDeep(q);
    }
    if (FORMULA == F_MANDELBOX) {
        return deBoxDeep(q);
    }
    if (FORMULA == F_MENGER) {
        return deMengerDeep(q);
    }
    if (FORMULA == F_SIERPINSKI) {
        return deSierpinskiDeep(q);
    }
    if (FORMULA == F_QUATJULIA) {
        return deQuatJuliaDeep(q);
    }
    if (FORMULA == F_HYBRID) {
        return deHybridDeep(q);
    }
    return deKleinianDeep(q);
}

// World position of a shader position (f32: only for colouring and the
// bounding sphere).
fn worldPos(q: vec3<f32>) -> vec3<f32> {
    if (DEEP) {
        return G.camPos.xyz + (G.camLo.xyz + q);
    }
    return q;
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
    let row = worldPos(ro);
    let b = dot(row, rd);
    let c = dot(row, row) - R * R;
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
        h.eps = max((distOffset + h.t) * pixAng, G.deep.x);
        deEps = h.eps;
        d = DE(ro + rd * h.t);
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
        v = length(worldPos(p));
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
    var camQ = G.camPos.xyz;
    if (DEEP) {
        ro = vec3<f32>(0.0);
        camQ = vec3<f32>(0.0);
    }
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

    if (G.post2.w > 1.5) {
        // debug output (headless --debug-de T): DE at distance T along the ray
        deEps = G.deep.x;
        return vec4<f32>(DE(ro + rd * G.post2.z), 0.0, 0.0, 0.0);
    }
    for (var b = 0; b <= bounces; b++) {
        let m = march(ro, rd, dist);
        if (G.post2.w > 0.5) {
            // debug output (headless --debug-march): hit distance, hit, steps, threshold
            return vec4<f32>(m.t, select(0.0, 1.0, m.hit), f32(m.steps), m.eps);
        }
        let t = m.t;
        let eps = m.eps;
        let g = f32(m.steps) / f32(maxSteps);
        let glowC = G.glow.rgb * G.glow.w * g * g;

        if (!m.hit) {
            col += thr * (sky(rd) + glowC);
            break;
        }

        let p = ro + rd * t;
        deEps = eps * 0.5;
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
        let Lh = normalize(camQ - p);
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
