// Shared by refl_trace.comp and refl_resolve.comp (Lumen-style traced reflections).
// Needs: PI, pcs.frame, uDepth.
#ifndef REFL_COMMON_GLSL
#define REFL_COMMON_GLSL

vec3 reconstructWS(vec2 uv, float d) {
    vec4 h = pcs.frame.f.invViewProj * vec4(uv * 2.0 - 1.0, d, 1.0);
    return h.xyz / h.w;
}
float viewDepthOf(vec2 uv, float d) {
    if ((pcs.frame.f.flags & FRAME_ORTHO) == 0u) return pcs.frame.f.znear / max(d, 1e-9);  // reverse-Z infinite
    return dot(reconstructWS(uv, d) - pcs.frame.f.camPos, pcs.frame.f.camForward);
}
vec3 viewVector(vec3 P) {
    return (pcs.frame.f.flags & FRAME_ORTHO) != 0u ? -pcs.frame.f.camForward : normalize(pcs.frame.f.camPos - P);
}

// The full-resolution pixel a half-resolution ray texel traces this frame: the 4 pixels of each 2x2 block take
// turns (like Lumen's downsampled tracing); spatial + temporal reuse fills in the others.
ivec2 rayOriginPixel(ivec2 q, uint frame) {
    const ivec2 order[4] = ivec2[](ivec2(0, 0), ivec2(1, 1), ivec2(1, 0), ivec2(0, 1));
    return q * 2 + order[frame & 3u];
}

float D_GGX(float NoH, float a) {
    float a2 = a * a;
    float d = NoH * NoH * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}
float V_SmithGGXCorrelated(float NoV, float NoL, float a) {
    float a2 = a * a;
    float gv = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
    float gl = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}
float G1_Smith(float NoV, float a) {
    float a2 = a * a;
    return 2.0 * NoV / (NoV + sqrt(a2 + (1.0 - a2) * NoV * NoV));
}

// Visible-normal sampling of GGX (Heitz 2018), in the tangent frame (z = normal).
vec3 sampleGGXVNDF(vec3 Ve, float a, vec2 u) {
    vec3 Vh = normalize(vec3(a * Ve.x, a * Ve.y, Ve.z));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    vec3 T1 = lensq > 0.0 ? vec3(-Vh.y, Vh.x, 0.0) * inversesqrt(lensq) : vec3(1.0, 0.0, 0.0);
    vec3 T2 = cross(Vh, T1);
    float r = sqrt(u.x);
    float phi = 2.0 * PI * u.y;
    float t1 = r * cos(phi), t2 = r * sin(phi);
    float s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(max(1.0 - t1 * t1, 0.0)) + s * t2;
    vec3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    return normalize(vec3(a * Nh.x, a * Nh.y, max(0.0, Nh.z)));
}
// pdf of the reflected direction L for VNDF sampling.
float pdfGGXVNDF(float NoV, float NoH, float a) {
    return D_GGX(NoH, a) * G1_Smith(max(NoV, 1e-4), a) / (4.0 * max(NoV, 1e-4));
}

mat3 tangentFrame(vec3 N) {
    vec3 up = abs(N.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 T = normalize(cross(up, N));
    return mat3(T, cross(N, T), N);
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

#endif
