#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec4 vCurClip;
layout(location = 3) in vec4 vPrevClip;
layout(location = 4) flat in uint vInstance;
layout(location = 5) flat in uint vMeshlet;
layout(location = 6) flat in uint vLevel;

layout(location = 0) out vec4 outBase;      // RGBA8 sRGB: base colour, roughness
layout(location = 1) out vec4 outNormal;    // RGBA16F: world normal, metallic
layout(location = 2) out vec2 outVelocity;  // RG16F
layout(location = 3) out vec4 outEmission;  // RGBA16F: emission

vec3 hashColor(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return vec3(float(x & 255u), float((x >> 8) & 255u), float((x >> 16) & 255u)) / 255.0;
}

void main() {
    vec2 cur = vCurClip.xy / vCurClip.w;
    vec2 prev = vPrevClip.xy / vPrevClip.w;
    outVelocity = (cur - prev) * 0.5;

    Instance inst = pc.instances.i[vInstance];
    float nlen = length(vNormal);
    vec3 N = nlen > 1e-8 ? vNormal / nlen : vec3(0.0, 0.0, 1.0);
    if (!gl_FrontFacing) N = -N;

    float roughness = clamp(inst.roughness, 0.045, 1.0);
    // Geometric specular anti-aliasing (Kaplanyan/Tokuyoshi): widen the lobe where the
    // normal changes faster than a pixel can resolve -> no sparkling highlights.
    vec3 dndx = dFdx(N), dndy = dFdy(N);
    float variance = 0.25 * (dot(dndx, dndx) + dot(dndy, dndy));
    float a = roughness * roughness;
    float a2 = clamp(a * a + min(2.0 * variance, 0.18), 0.0, 1.0);
    roughness = sqrt(sqrt(a2));

    vec3 base = inst.baseColor.rgb;
    vec3 emission = inst.emission;
    float metallic = inst.metallic;
    if (pc.frame.f.debugMode == DEBUG_MESHLETS) {
        emission = hashColor(vMeshlet * 1664525u + vInstance * 22695477u) * (0.25 + 0.5 * (N.z * 0.5 + 0.5));
        base = vec3(0.0);
        metallic = 0.0;
    } else if (pc.frame.f.debugMode == DEBUG_LOD) {
        const vec3 levels[8] = vec3[](vec3(0.2, 0.9, 0.3), vec3(0.2, 0.6, 1.0), vec3(0.6, 0.3, 1.0), vec3(1.0, 0.3, 0.8),
                                      vec3(1.0, 0.35, 0.2), vec3(1.0, 0.7, 0.1), vec3(1.0, 1.0, 0.3), vec3(1.0, 1.0, 1.0));
        emission = levels[min(vLevel, 7u)] * (0.25 + 0.5 * (N.z * 0.5 + 0.5));
        base = vec3(0.0);
        metallic = 0.0;
    }
    outBase = vec4(base, roughness);
    outNormal = vec4(N, metallic);
    outEmission = vec4(emission, 1.0);
}
