// Double-float arithmetic for deep zoom: a number is the unevaluated sum
// hi + lo of two f32s, which gives about 48 significant bits (f64 has 53).
// Only plain f32 add, multiply, divide and square root are used, so this
// works on every backend, WebGL2 and phones included.
//
// Scalars are vec2<f32>(hi, lo). Vectors are D3 (hi and lo vec3s); the vector
// functions are the scalar ones applied to each component.
//
// opq() returns its argument unchanged, through an integer XOR with a zero the
// compiler cannot know (from G.camLo.w), so no float algebra can cross it.
// Every intermediate of the error terms goes through it: GPU compilers may
// reorder or factor float arithmetic (Mesa does), and reordering
// (a - (s - v)) + (b - v) cancels v and loses the error term.
// splitHi() takes the top 12 significant bits with a bit mask, so every
// partial product in twoProd is exact (also when the compiler fuses a
// multiply and an add).

// a zero the compiler cannot know: G.camLo.w is always 1.0 (0x3F800000)
fn opqMask() -> u32 {
    return bitcast<u32>(G.camLo.w) ^ 0x3F800000u;
}

fn opq(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ opqMask());
}

fn opq3(x: vec3<f32>) -> vec3<f32> {
    return bitcast<vec3<f32>>(bitcast<vec3<u32>>(x) ^ vec3<u32>(opqMask()));
}

// ---------------------------------------------------------------- scalars

fn twoSum(a: f32, b: f32) -> vec2<f32> {
    let s = opq(a + b);
    let v = opq(s - a);
    let u = opq(s - v);
    return vec2<f32>(s, opq(a - u) + opq(b - v));
}

// needs |a| >= |b|
fn quickTwoSum(a: f32, b: f32) -> vec2<f32> {
    let s = opq(a + b);
    return vec2<f32>(s, b - opq(s - a));
}

fn splitHi(a: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(a) & 0xFFFFF000u);
}

fn twoProd(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let ah = splitHi(a);
    let al = a - ah;
    let bh = splitHi(b);
    let bl = b - bh;
    let e1 = opq(ah * bh - p);
    let e2 = opq(e1 + ah * bl);
    let e3 = opq(e2 + al * bh);
    return vec2<f32>(p, e3 + al * bl);
}

fn df(a: f32) -> vec2<f32> {
    return vec2<f32>(a, 0.0);
}

fn dfAdd(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    var s = twoSum(a.x, b.x);
    let t = twoSum(a.y, b.y);
    s.y += t.x;
    s = quickTwoSum(s.x, s.y);
    s.y += t.y;
    return quickTwoSum(s.x, s.y);
}

fn dfSub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return dfAdd(a, -b);
}

fn dfAddF(a: vec2<f32>, b: f32) -> vec2<f32> {
    var s = twoSum(a.x, b);
    s.y += a.y;
    return quickTwoSum(s.x, s.y);
}

fn dfMul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    var p = twoProd(a.x, b.x);
    p.y += a.x * b.y + a.y * b.x;
    return quickTwoSum(p.x, p.y);
}

fn dfMulF(a: vec2<f32>, b: f32) -> vec2<f32> {
    var p = twoProd(a.x, b);
    p.y += a.y * b;
    return quickTwoSum(p.x, p.y);
}

fn dfSqr(a: vec2<f32>) -> vec2<f32> {
    var p = twoProd(a.x, a.x);
    p.y += 2.0 * a.x * a.y;
    return quickTwoSum(p.x, p.y);
}

fn dfDiv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let q1 = a.x / b.x;
    let r = dfSub(a, dfMulF(b, q1));
    let q2 = r.x / b.x;
    let r2 = dfSub(r, dfMulF(b, q2));
    let q3 = r2.x / b.x;
    return dfAddF(quickTwoSum(q1, q2), q3);
}

fn dfSqrt(a: vec2<f32>) -> vec2<f32> {
    if (a.x <= 0.0) {
        return vec2<f32>(0.0);
    }
    let s = sqrt(a.x);
    let r = dfSub(a, twoProd(s, s));
    return quickTwoSum(s, r.x * 0.5 / s);
}

// a < b, also when the high parts are equal
fn dfLess(a: vec2<f32>, b: vec2<f32>) -> bool {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

fn dfAbs(a: vec2<f32>) -> vec2<f32> {
    if (dfLess(a, vec2<f32>(0.0))) {
        return -a;
    }
    return a;
}

// ---------------------------------------------------------------- vectors

struct D3 {
    h: vec3<f32>,
    l: vec3<f32>,
};

fn twoSum3(a: vec3<f32>, b: vec3<f32>) -> D3 {
    let s = opq3(a + b);
    let v = opq3(s - a);
    let u = opq3(s - v);
    return D3(s, opq3(a - u) + opq3(b - v));
}

fn quickTwoSum3(a: vec3<f32>, b: vec3<f32>) -> D3 {
    let s = opq3(a + b);
    return D3(s, b - opq3(s - a));
}

fn splitHi3(a: vec3<f32>) -> vec3<f32> {
    return bitcast<vec3<f32>>(bitcast<vec3<u32>>(a) & vec3<u32>(0xFFFFF000u));
}

fn twoProd3(a: vec3<f32>, b: vec3<f32>) -> D3 {
    let p = a * b;
    let ah = splitHi3(a);
    let al = a - ah;
    let bh = splitHi3(b);
    let bl = b - bh;
    let e1 = opq3(ah * bh - p);
    let e2 = opq3(e1 + ah * bl);
    let e3 = opq3(e2 + al * bh);
    return D3(p, e3 + al * bl);
}

fn d3Neg(a: D3) -> D3 {
    return D3(-a.h, -a.l);
}

fn d3Add(a: D3, b: D3) -> D3 {
    var s = twoSum3(a.h, b.h);
    let t = twoSum3(a.l, b.l);
    s.l += t.h;
    s = quickTwoSum3(s.h, s.l);
    s.l += t.l;
    return quickTwoSum3(s.h, s.l);
}

fn d3Sub(a: D3, b: D3) -> D3 {
    return d3Add(a, d3Neg(b));
}

fn d3AddF(a: D3, b: vec3<f32>) -> D3 {
    var s = twoSum3(a.h, b);
    s.l += a.l;
    return quickTwoSum3(s.h, s.l);
}

// component-wise product
fn d3Mul(a: D3, b: D3) -> D3 {
    var p = twoProd3(a.h, b.h);
    p.l += a.h * b.l + a.l * b.h;
    return quickTwoSum3(p.h, p.l);
}

fn d3MulF(a: D3, b: vec3<f32>) -> D3 {
    var p = twoProd3(a.h, b);
    p.l += a.l * b;
    return quickTwoSum3(p.h, p.l);
}

fn d3Scale(a: D3, s: vec2<f32>) -> D3 {
    return d3Mul(a, D3(vec3<f32>(s.x), vec3<f32>(s.y)));
}

fn d3X(a: D3) -> vec2<f32> {
    return vec2<f32>(a.h.x, a.l.x);
}

fn d3Y(a: D3) -> vec2<f32> {
    return vec2<f32>(a.h.y, a.l.y);
}

fn d3Z(a: D3) -> vec2<f32> {
    return vec2<f32>(a.h.z, a.l.z);
}

fn d3(x: vec2<f32>, y: vec2<f32>, z: vec2<f32>) -> D3 {
    return D3(vec3<f32>(x.x, y.x, z.x), vec3<f32>(x.y, y.y, z.y));
}

fn d3Dot(a: D3, b: D3) -> vec2<f32> {
    let p = d3Mul(a, b);
    return dfAdd(dfAdd(d3X(p), d3Y(p)), d3Z(p));
}

// dot with an f32 vector (a row of a constant matrix)
fn d3DotF(a: D3, b: vec3<f32>) -> vec2<f32> {
    let p = d3MulF(a, b);
    return dfAdd(dfAdd(d3X(p), d3Y(p)), d3Z(p));
}

// rounds to f32
fn d3F(a: D3) -> vec3<f32> {
    return a.h + a.l;
}
