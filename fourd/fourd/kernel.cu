// Raymarch a 3D slice of a rotated 4D signed distance field.
//
// For each camera ray we march a point p3 through ordinary 3D space, lift it
// to 4D as p4 = R * (p3.x, p3.y, p3.z, w_slice), and evaluate the 4D distance
// function there. That value is the distance in the sliced 3D field, so it can
// be marched on exactly as a 3D SDF would be. Normals come from central
// differences in 3D on the sliced field, not in 4D.
//
// The payoff is that as R and w_slice change, the surface changes *topology* -
// handles appear from nothing, components merge, holes close - which no amount
// of rotating a wireframe can convey.
//
// Everything is fused into one kernel: the march loop, shading, ambient
// occlusion and shadows all keep their state in registers. Expressing the same
// thing as chained array operations would re-read global memory at every one
// of ~128 march steps.

#define PI 3.14159265358979f

// ---------------------------------------------------------------- utility

__device__ __forceinline__ float3 mk3(float x, float y, float z) {
    float3 v; v.x = x; v.y = y; v.z = z; return v;
}
__device__ __forceinline__ float3 operator+(float3 a, float3 b) { return mk3(a.x+b.x, a.y+b.y, a.z+b.z); }
__device__ __forceinline__ float3 operator-(float3 a, float3 b) { return mk3(a.x-b.x, a.y-b.y, a.z-b.z); }
__device__ __forceinline__ float3 operator*(float3 a, float s)   { return mk3(a.x*s, a.y*s, a.z*s); }
__device__ __forceinline__ float3 operator*(float3 a, float3 b)  { return mk3(a.x*b.x, a.y*b.y, a.z*b.z); }
__device__ __forceinline__ float dot3(float3 a, float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ __forceinline__ float len3(float3 a) { return sqrtf(dot3(a,a)); }
__device__ __forceinline__ float3 norm3(float3 a) { float l = rsqrtf(fmaxf(dot3(a,a), 1e-20f)); return a * l; }
__device__ __forceinline__ float3 cross3(float3 a, float3 b) {
    return mk3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}
__device__ __forceinline__ float clampf(float x, float a, float b) { return fminf(fmaxf(x,a), b); }
__device__ __forceinline__ float mixf(float a, float b, float t) { return a + (b-a)*t; }
__device__ __forceinline__ float3 mix3(float3 a, float3 b, float t) {
    return mk3(mixf(a.x,b.x,t), mixf(a.y,b.y,t), mixf(a.z,b.z,t));
}
__device__ __forceinline__ float smin(float a, float b, float k) {
    float h = clampf(0.5f + 0.5f*(b-a)/k, 0.0f, 1.0f);
    return mixf(b, a, h) - k*h*(1.0f-h);
}

// Deterministic hash. Every random value in this renderer is a pure function
// of (frame, subframe, sample, pixel) - never of a stateful generator - so a
// resumed run reproduces an uninterrupted one bit for bit.
__device__ __forceinline__ unsigned int hashu(unsigned int x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16; return x;
}
__device__ __forceinline__ float hashf(unsigned int x) {
    return (float)(hashu(x) & 0x00ffffffu) / 16777216.0f;
}

// ------------------------------------------------------- 4D rotation & lift

struct Lift {
    float m[16];      // R, row-major
    float w_slice;
    float persp;      // d_w / (d_w - w_slice), the w-perspective scale
};

__device__ __forceinline__ void lift4(const Lift& L, float3 p, float* out4) {
    // Apply w-perspective to the slice before lifting: a brighter timbre pulls
    // d_w closer and exaggerates the perspective, exactly as it does for the
    // wireframe projection. d_w is clamped upstream so this can never divide
    // by zero.
    float x = p.x * L.persp, y = p.y * L.persp, z = p.z * L.persp, w = L.w_slice;
    out4[0] = L.m[0]*x + L.m[1]*y + L.m[2]*z + L.m[3]*w;
    out4[1] = L.m[4]*x + L.m[5]*y + L.m[6]*z + L.m[7]*w;
    out4[2] = L.m[8]*x + L.m[9]*y + L.m[10]*z + L.m[11]*w;
    out4[3] = L.m[12]*x + L.m[13]*y + L.m[14]*z + L.m[15]*w;
}

// ------------------------------------------------------- 4D distance fields

// Duocylinder: the product of two discs, built from sqrt(x^2+y^2) and
// sqrt(z^2+w^2). Intrinsically 4D with no 3D analogue, and its slices are
// strange in a way a hypersphere's are not.
__device__ __forceinline__ float sdDuocylinder(const float* p, float r1, float r2, float round) {
    float a = sqrtf(p[0]*p[0] + p[1]*p[1]) - r1;
    float b = sqrtf(p[2]*p[2] + p[3]*p[3]) - r2;
    float outside = sqrtf(fmaxf(a,0.0f)*fmaxf(a,0.0f) + fmaxf(b,0.0f)*fmaxf(b,0.0f));
    return fminf(fmaxf(a,b), 0.0f) + outside - round;
}

// Clifford torus: the flat torus sitting on the 3-sphere where both radii are
// 1/sqrt(2). This is Hopf fibration territory.
__device__ __forceinline__ float sdCliffordTorus(const float* p, float r, float thick) {
    float a = sqrtf(p[0]*p[0] + p[1]*p[1]);
    float b = sqrtf(p[2]*p[2] + p[3]*p[3]);
    float da = a - r, db = b - r;
    return sqrtf(da*da + db*db) - thick;
}

// 4D gyroid: an isosurface of a trigonometric field in four variables. Slices
// are richly connected and change genus constantly.
__device__ __forceinline__ float sdGyroid(const float* p, float freq, float thick, float bound) {
    float x = p[0]*freq, y = p[1]*freq, z = p[2]*freq, w = p[3]*freq;
    float g = sinf(x)*cosf(y) + sinf(y)*cosf(z) + sinf(z)*cosf(w) + sinf(w)*cosf(x);
    // Divide by the field's actual Lipschitz constant so this is a genuine
    // distance *underestimate*.
    //
    // Each partial derivative is f*(cos cos - sin sin), bounded by 2f, and
    // there are four of them, so |grad g| <= sqrt(4*(2f)^2) = 4f. Dividing by
    // 2f (as this did originally) overestimates the safe step by 2x, which
    // overshoots thin membranes: at the settings in use, 10.3% of pixels
    // disagreed with a finer march. With the correct divisor the march can
    // take a *larger* fraction of the estimate and still never overshoot -
    // more accurate and faster at the same time.
    float d = (fabsf(g) - thick) / (freq * 4.0f);
    float sphere = sqrtf(p[0]*p[0] + p[1]*p[1] + p[2]*p[2] + p[3]*p[3]) - bound;
    return fmaxf(d, sphere);
}

// Tesseract as an SDF: mostly a legibility anchor, since it is the shape
// people recognise.
__device__ __forceinline__ float sdTesseract(const float* p, float b, float round) {
    float q0 = fabsf(p[0])-b, q1 = fabsf(p[1])-b, q2 = fabsf(p[2])-b, q3 = fabsf(p[3])-b;
    float m0 = fmaxf(q0,0.0f), m1 = fmaxf(q1,0.0f), m2 = fmaxf(q2,0.0f), m3 = fmaxf(q3,0.0f);
    float outside = sqrtf(m0*m0 + m1*m1 + m2*m2 + m3*m3);
    float inside = fminf(fmaxf(q0, fmaxf(q1, fmaxf(q2, q3))), 0.0f);
    return outside + inside - round;
}

// 4D metaballs, centres driven by chroma.
__device__ __forceinline__ float sdMetaballs(const float* p, const float* c, int n, float k) {
    float d = 1e9f;
    for (int i = 0; i < n; ++i) {
        float dx = p[0]-c[i*5+0], dy = p[1]-c[i*5+1];
        float dz = p[2]-c[i*5+2], dw = p[3]-c[i*5+3];
        float s = sqrtf(dx*dx + dy*dy + dz*dz + dw*dw) - c[i*5+4];
        d = (i == 0) ? s : smin(d, s, k);
    }
    return d;
}

// ----------------------------------------------------------------- scene

struct Scene {
    int obj;
    float pa, pb, pc;          // per-object shape parameters
    const float* balls;
    int n_balls;
    float ball_k;
    float ctrl_angle;          // 3D control object, rotating only in xy
    float ctrl_scale;
    float3 ctrl_c;             // centre, placed in CAMERA space (see below)
    int show_ctrl;
};

__device__ float sdObject(const Scene& S, const float* p4) {
    switch (S.obj) {
        case 0: return sdDuocylinder(p4, S.pa, S.pb, S.pc);
        case 1: return sdCliffordTorus(p4, S.pa, S.pb);
        case 2: return sdGyroid(p4, S.pa, S.pb, S.pc);
        case 3: return sdTesseract(p4, S.pa, S.pc);
        case 4: return sdMetaballs(p4, S.balls, S.n_balls, S.ball_k);
    }
    return 1e9f;
}

// The 3D control object: a plain torus that rotates only in xy. It gives the
// eye a baseline for what ordinary rotation looks like, so the 4D object's
// behaviour reads as contrastive rather than absolute. Without it, correct 4D
// rotation and arbitrary morphing look equally like wobbling.
__device__ float sdControl(const Scene& S, float3 p) {
    float3 q = p - S.ctrl_c;
    float ca = cosf(S.ctrl_angle), sa = sinf(S.ctrl_angle);
    float3 r = mk3(ca*q.x - sa*q.y, sa*q.x + ca*q.y, q.z);
    r = r * (1.0f / S.ctrl_scale);
    float2 t; t.x = sqrtf(r.x*r.x + r.z*r.z) - 0.62f; t.y = r.y;
    return (sqrtf(t.x*t.x + t.y*t.y) - 0.24f) * S.ctrl_scale;
}

// Distance in the sliced 3D field. `which` reports what was hit so shading can
// treat the control object differently.
__device__ __forceinline__ float map(const Scene& S, const Lift& L, float3 p, int* which) {
    float p4[4];
    lift4(L, p, p4);
    // sdObject measures distance in the *lifted* 4D space, but the ray marches
    // in p3, and lift4 scales the first three coordinates by `persp`. A step of
    // length L in p3 therefore covers persp*L in 4D, so an undivided distance
    // overshoots by exactly that factor whenever persp > 1 (it reaches ~1.8
    // here when a bright timbre pulls d_w close).
    //
    // This applies to every object; it was simply most visible on the gyroid,
    // whose membranes are thin enough to be stepped straight through.
    float d = sdObject(S, p4) / fmaxf(L.persp, 1e-6f);
    if (which) *which = 0;
    if (S.show_ctrl) {
        float dc = sdControl(S, p);
        if (dc < d) { d = dc; if (which) *which = 1; }
    }
    return d;
}

// Normals by central differences in 3D on the sliced field - not in 4D. The
// surface being shaded is the slice, so its normal is a 3D quantity.
__device__ float3 normalAt(const Scene& S, const Lift& L, float3 p, float eps) {
    float dx = map(S, L, p + mk3(eps,0,0), 0) - map(S, L, p - mk3(eps,0,0), 0);
    float dy = map(S, L, p + mk3(0,eps,0), 0) - map(S, L, p - mk3(0,eps,0), 0);
    float dz = map(S, L, p + mk3(0,0,eps), 0) - map(S, L, p - mk3(0,0,eps), 0);
    return norm3(mk3(dx, dy, dz));
}

__device__ float ambientOcclusion(const Scene& S, const Lift& L, float3 p, float3 n, int steps) {
    float occ = 0.0f, sca = 1.0f;
    for (int i = 0; i < steps; ++i) {
        float h = 0.012f + 0.13f * (float)i / (float)steps;
        float d = map(S, L, p + n * h, 0);
        occ += (h - d) * sca;
        sca *= 0.86f;
    }
    return clampf(1.0f - 2.4f * occ, 0.0f, 1.0f);
}

__device__ float softShadow(const Scene& S, const Lift& L, float3 p, float3 ldir,
                            float ksoft, int steps, float step_scale) {
    float res = 1.0f, t = 0.03f;
    for (int i = 0; i < steps && t < 6.0f; ++i) {
        float h = map(S, L, p + ldir * t, 0) * step_scale;
        if (h < 1e-4f) return 0.0f;
        res = fminf(res, ksoft * h / t);
        t += clampf(h, 0.012f, 0.22f);
    }
    return clampf(res, 0.0f, 1.0f);
}

// ------------------------------------------------------------- palette
//
// Two colour channels carry information rather than decoration:
//   - `w`, the w-coordinate of the point on the unrotated object, so the
//     fourth dimension is visible as data instead of being inferable only
//     from silhouette changes;
//   - a fixed 4D cell tint, so a viewer can lock onto one region and watch it
//     pass through another.

__device__ float3 wRamp(float t, float shift, float hue) {
    t = clampf(t, 0.0f, 1.0f);
    float3 cool = mk3(0.13f, 0.40f, 0.95f);
    float3 mid  = mk3(0.75f, 0.55f, 0.95f);
    float3 warm = mk3(1.00f, 0.62f, 0.24f);
    float3 c = (t < 0.5f) ? mix3(cool, mid, t*2.0f) : mix3(mid, warm, (t-0.5f)*2.0f);
    // hue rotates slowly per segment; shift marks isoclinic windows with a
    // subtle change in the ramp rather than a flash.
    float a = hue * 2.0f * PI;
    float ca = cosf(a), sa = sinf(a);
    float3 g = mk3(0.299f, 0.587f, 0.114f);
    float lum = dot3(c, g);
    c = mix3(mk3(lum,lum,lum), c, 0.82f + 0.18f*ca);
    c = mk3(c.x*(1.0f+0.16f*sa), c.y*(1.0f-0.09f*sa), c.z*(1.0f+0.11f*ca));
    c = mix3(c, mk3(0.30f, 1.00f, 0.85f), 0.22f * shift);
    return c;
}

// A stable 4D texture: fixed in object space, so a region keeps its identity
// no matter how the object is rotated or which slice is being shown.
__device__ float cellTint(const float* p4, float scale) {
    float s = sinf(p4[0]*scale) * sinf(p4[1]*scale) * sinf(p4[2]*scale) * sinf(p4[3]*scale);
    return 0.5f + 0.5f * s;
}

// ------------------------------------------------------------- the kernel

extern "C" __global__ void march(
    const float* __restrict__ R,        // 16, row-major 4x4
    const float* __restrict__ balls,    // metaball centres, 5 floats each
    float* __restrict__ accum,          // W*H*3, accumulated linear radiance
    int W, int H,
    float w_slice, float persp,
    float cam_dist, float cam_yaw, float cam_pitch, float fov,
    float aperture, float focus,
    int obj, float pa, float pb, float pc,
    int n_balls, float ball_k,
    float ctrl_angle, float ctrl_scale, float ctrl_x, float ctrl_y, int show_ctrl,
    float hue, float iso_shift, float cell_scale,
    float exposure, float w_extent,
    int spp, int max_steps, int ao_steps, int shadow_steps,
    float step_scale, float eps_scale,
    unsigned int seed)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= W * H) return;
    int px = idx % W, py = idx / W;

    Lift L;
    for (int i = 0; i < 16; ++i) L.m[i] = R[i];
    L.w_slice = w_slice;
    L.persp = persp;

    Scene S;
    S.obj = obj; S.pa = pa; S.pb = pb; S.pc = pc;
    S.balls = balls; S.n_balls = n_balls; S.ball_k = ball_k;
    S.ctrl_angle = ctrl_angle; S.ctrl_scale = ctrl_scale;
    S.show_ctrl = show_ctrl;

    // camera basis
    float cy = cosf(cam_yaw), sy = sinf(cam_yaw);
    float cp = cosf(cam_pitch), sp = sinf(cam_pitch);
    float3 eye = mk3(sy*cp*cam_dist, sp*cam_dist, -cy*cp*cam_dist);
    float3 fwd = norm3(mk3(0,0,0) - eye);
    float3 right = norm3(cross3(fwd, mk3(0,1,0)));
    float3 up = cross3(right, fwd);

    // The control object is placed in CAMERA space, not world space.
    //
    // Anchored to the world it swung with the camera: by the later segments
    // the orbit had carried it close to the lens and it filled a third of the
    // frame, which is the opposite of a quiet reference. Camera-relative
    // placement keeps it the same size, in the same corner, all the way
    // through - which is what makes it usable as a baseline for what ordinary
    // rotation looks like.
    S.ctrl_c = eye + fwd * cam_dist + right * ctrl_x + up * ctrl_y;

    float3 sum = mk3(0,0,0);
    float invH = 1.0f / (float)H;

    for (int s = 0; s < spp; ++s) {
        unsigned int h0 = hashu(seed ^ hashu(idx * 9781u + s * 6151u));
        float jx = hashf(h0) - 0.5f;
        float jy = hashf(h0 ^ 0x9e3779b9u) - 0.5f;

        float u = (2.0f*((float)px + 0.5f + jx) - (float)W) * invH;
        float v = -(2.0f*((float)py + 0.5f + jy) - (float)H) * invH;

        float3 dir = norm3(fwd + right * (u * fov) + up * (v * fov));
        float3 org = eye;

        // Depth of field: jitter the ray across a finite aperture and re-aim
        // at the focal point.
        if (aperture > 1e-6f) {
            float a = hashf(h0 ^ 0x85ebca6bu) * 2.0f * PI;
            float r = sqrtf(hashf(h0 ^ 0xc2b2ae35u)) * aperture;
            float3 off = right * (cosf(a)*r) + up * (sinf(a)*r);
            float3 fp = org + dir * focus;
            org = org + off;
            dir = norm3(fp - org);
        }

        // march
        float t = 0.0f;
        int hit = 0, which = 0;
        for (int i = 0; i < max_steps; ++i) {
            float3 p = org + dir * t;
            float d = map(S, L, p, &which);
            if (d < 1e-4f * (1.0f + t)) { hit = 1; break; }
            t += d * step_scale;
            if (t > 14.0f) break;
        }

        float3 col;
        if (hit) {
            float3 p = org + dir * t;
            float eps = eps_scale * (1.0f + t * 0.25f);
            float3 n = normalAt(S, L, p, eps);

            float p4[4];
            lift4(L, p, p4);

            float3 base;
            if (which == 1) {
                // the 3D control object: deliberately desaturated so it reads
                // as a reference rather than as part of the 4D form
                base = mk3(0.42f, 0.44f, 0.50f);
            } else {
                float wt = clampf(p4[3] / fmaxf(w_extent, 1e-4f) * 0.5f + 0.5f, 0.0f, 1.0f);
                base = wRamp(wt, iso_shift, hue);
                float tint = cellTint(p4, cell_scale);
                base = mix3(base, base * mk3(1.25f, 1.10f, 0.80f), 0.28f * tint);
            }

            float3 l1 = norm3(mk3(0.55f, 0.72f, -0.42f));
            float3 l2 = norm3(mk3(-0.62f, 0.28f, -0.55f));
            float ao = (ao_steps > 0) ? ambientOcclusion(S, L, p, n, ao_steps) : 1.0f;
            float sh = (shadow_steps > 0)
                     ? softShadow(S, L, p + n * 0.006f, l1, 12.0f, shadow_steps, step_scale)
                     : 1.0f;

            float diff1 = fmaxf(dot3(n, l1), 0.0f) * sh;
            float diff2 = fmaxf(dot3(n, l2), 0.0f) * 0.45f;
            float3 hv = norm3(l1 - dir);
            // Clamp both powf bases into [0,1]. A central-difference normal is
            // only unit length to within rounding, so a dot product can come
            // back at 1.0000001, and powf() with a *float* exponent on a
            // negative base is NaN - which showed up as a few dead pixels
            // right at the centre of the object.
            float spec = powf(clampf(dot3(n, hv), 0.0f, 1.0f), 48.0f) * sh * 0.55f;
            float fres = powf(clampf(1.0f - dot3(n, dir * -1.0f), 0.0f, 1.0f), 4.0f);

            float3 key = mk3(1.00f, 0.94f, 0.86f);
            float3 fill = mk3(0.42f, 0.55f, 0.85f);
            col = base * (key * diff1 + fill * diff2 + mk3(0.10f,0.12f,0.18f) * ao);
            col = col + mk3(spec, spec, spec) * key;
            col = col + base * (0.30f * fres * ao);
            col = col * ao;
            // distance haze, so depth reads without a fog plane
            float haze = 1.0f - expf(-t * 0.055f);
            col = mix3(col, mk3(0.020f, 0.026f, 0.045f), haze * 0.55f);
        } else {
            // background: a soft vertical gradient, kept very dark so the
            // object carries the frame
            float g = clampf(0.5f + 0.5f * dir.y, 0.0f, 1.0f);
            col = mix3(mk3(0.008f, 0.010f, 0.020f), mk3(0.030f, 0.034f, 0.058f), g);
        }
        sum = sum + col;
    }

    float inv = exposure / (float)spp;
    // Accumulate in linear light. Tonemapping and grading happen in Phase 8,
    // reading the rendered frames - baking a look in here would mean
    // re-rendering to change it.
    accum[idx*3+0] += sum.x * inv;
    accum[idx*3+1] += sum.y * inv;
    accum[idx*3+2] += sum.z * inv;
}

// A thin bar in the corner showing the current slice depth against the
// object's w extent. Small and low contrast: a readout, not a graphic.
extern "C" __global__ void overlay(
    float* __restrict__ img, int W, int H, float frac, float alpha)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= W * H) return;
    int px = idx % W, py = idx / W;

    int m = H / 26;                 // margin
    int bw = H / 3;                 // bar length
    int bh = fmaxf((float)(H / 220), 2.0f);
    int x0 = W - m - bw, y0 = H - m - bh;

    if (px < x0 - 2 || px > x0 + bw + 2 || py < y0 - 2 || py > y0 + bh + 2) return;

    int inside = (px >= x0 && px <= x0 + bw && py >= y0 && py <= y0 + bh);
    float track = inside ? 0.24f : 0.0f;
    int knob_x = x0 + (int)(frac * (float)bw);
    int on_knob = (abs(px - knob_x) <= 1 && py >= y0 - 2 && py <= y0 + bh + 2);
    float v = on_knob ? 0.85f : track;
    if (v <= 0.0f) return;
    img[idx*3+0] = mixf(img[idx*3+0], v * 0.9f, alpha);
    img[idx*3+1] = mixf(img[idx*3+1], v * 1.0f, alpha);
    img[idx*3+2] = mixf(img[idx*3+2], v * 1.0f, alpha);
}
