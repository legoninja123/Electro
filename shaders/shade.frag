#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec4 vCurClip;
layout(location = 3) in vec4 vPrevClip;
layout(location = 4) flat in uint vInstance;
layout(location = 5) flat in uint vMeshlet;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec2 outVelocity;

const float PI = 3.14159265359;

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

vec3 F_Schlick(vec3 f0, float VoH) {
    float f = pow(1.0 - VoH, 5.0);
    return f0 + (1.0 - f0) * f;
}

// Karis' analytic approximation of the split-sum environment BRDF.
vec2 envBRDFApprox(float NoV, float roughness) {
    const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    const vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
    return vec2(-1.04, 1.04) * a004 + r.zw;
}

vec3 hashColor(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return vec3(float(x & 255u), float((x >> 8) & 255u), float((x >> 16) & 255u)) / 255.0;
}

void main() {
    vec2 cur = vCurClip.xy / vCurClip.w;
    vec2 prev = vPrevClip.xy / vPrevClip.w;
    outVelocity = (cur - prev) * 0.5;

    Instance inst = pc.instances.i[vInstance];
    uint debugMode = pc.frame.f.debugMode;

    float nlen = length(vNormal);
    vec3 N = nlen > 1e-8 ? vNormal / nlen : vec3(0.0, 0.0, 1.0);
    if (!gl_FrontFacing) N = -N;

    if (debugMode == DEBUG_MESHLETS) {
        outColor = vec4(hashColor(vMeshlet * 1664525u + vInstance * 22695477u) * (0.35 + 0.65 * max(N.z * 0.5 + 0.5, 0.0)), 1.0);
        return;
    }
    if (debugMode == DEBUG_NORMALS) {
        outColor = vec4(N * 0.5 + 0.5, 1.0);
        return;
    }

    vec3 V = normalize(pc.frame.f.camPos - vWorldPos);
    vec3 L = -pc.frame.f.sunDir;
    vec3 H = normalize(V + L);
    float NoV = max(dot(N, V), 1e-4);
    float NoL = max(dot(N, L), 0.0);
    float NoH = max(dot(N, H), 0.0);
    float VoH = max(dot(V, H), 0.0);

    vec3 base = inst.baseColor.rgb;
    float metallic = clamp(inst.metallic, 0.0, 1.0);
    float roughness = clamp(inst.roughness, 0.045, 1.0);
    float a = roughness * roughness;
    // Geometric specular anti-aliasing (Kaplanyan/Tokuyoshi): widen the lobe where the
    // normal changes faster than a pixel can resolve -> no sparkling highlights.
    vec3 dndx = dFdx(N), dndy = dFdy(N);
    float variance = 0.25 * (dot(dndx, dndx) + dot(dndy, dndy));
    float a2 = clamp(a * a + min(2.0 * variance, 0.18), 0.0, 1.0);
    a = sqrt(a2);
    roughness = sqrt(a);
    vec3 f0 = mix(vec3(0.04), base, metallic);
    vec3 diffuseColor = base * (1.0 - metallic);

    // Direct sun light
    vec3 F = F_Schlick(f0, VoH);
    vec3 spec = D_GGX(NoH, a) * V_SmithGGXCorrelated(NoV, NoL, a) * F;
    vec3 diffuse = diffuseColor / PI * (1.0 - F);
    vec3 radiance = pc.frame.f.sunColor * pc.frame.f.sunIntensity;
    vec3 color = (diffuse + spec) * radiance * NoL;

    // Ambient from the world colour (uniform environment). Placeholder until GI lands.
    vec2 env = envBRDFApprox(NoV, roughness);
    float skyVis = 0.6 + 0.4 * (N.z * 0.5 + 0.5);  // cheap hemispheric term, replaced by GI later
    vec3 ambient = pc.frame.f.ambientColor * skyVis;
    color += diffuseColor * ambient + ambient * (f0 * env.x + env.y);
    color += inst.emission;

    outColor = vec4(max(color, vec3(0.0)), 1.0);
}
