#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "common.glsl"

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec4 vCurClip;
layout(location = 3) in vec4 vPrevClip;
layout(location = 4) flat in uint vInstance;
layout(location = 5) flat in uint vMeshlet;
layout(location = 6) flat in uint vLevel;
layout(location = 7) in vec2 vUV;

layout(set = 1, binding = 0) uniform sampler2D uTextures[];

vec4 sampleTex(int slot, vec2 uv) { return texture(uTextures[nonuniformEXT(slot)], uv, pc.frame.f.lodBias); }

// Normal mapping without stored tangents: cotangent frame from screen-space derivatives
// (Schueler, "Normal Mapping Without Precomputed Tangents"). OpenGL convention (+Y = +V), like Blender.
vec3 perturbNormal(vec3 N, vec3 P, vec2 uv, vec3 tangentNormal) {
    vec3 dp1 = dFdx(P), dp2 = dFdy(P);
    vec2 duv1 = dFdx(uv), duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N), dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float len2 = max(dot(T, T), dot(B, B));
    if (len2 < 1e-20) return N;
    float inv = inversesqrt(len2);
    return normalize(mat3(T * inv, B * inv, N) * tangentNormal);
}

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
    vec2 uv = materialUV(inst, vUV);
    if (inst.alphaCutoff > 0.0) {  // alpha clip (leaves, fences, decals)
        float alpha = inst.baseColor.a;
        if (inst.texAlpha >= 0) alpha *= sampleTex(inst.texAlpha, uv)[inst.alphaChannel];
        if (alpha < inst.alphaCutoff) discard;
    }
    float nlen = length(vNormal);
    vec3 N = nlen > 1e-8 ? vNormal / nlen : vec3(0.0, 0.0, 1.0);
    if (!gl_FrontFacing) N = -N;
    vec3 Ngeo = N;  // interpolated surface normal, before normal mapping
    float toksvigVariance = 0.0;
    if (inst.texNormal >= 0) {
        vec3 tn = sampleTex(inst.texNormal, uv).xyz * 2.0 - 1.0;
        if ((inst.flags & INST_NORMAL_FLIP_Y) != 0u) tn.y = -tn.y;  // DirectX normal map
        // Toksvig: filtered (mip-averaged) normals get shorter where the bumps are below pixel size.
        // Convert that lost length into roughness so sub-pixel bumps can't sparkle.
        float len = clamp(length(tn), 1e-3, 1.0);
        toksvigVariance = (1.0 - len) / len * min(inst.normalStrength, 2.0);
        tn.xy *= inst.normalStrength;
        N = perturbNormal(N, vWorldPos, uv, normalize(tn));
    }

    float roughness = inst.roughness;
    if (inst.texRough >= 0) roughness = remapRoughness(inst, sampleTex(inst.texRough, uv)[inst.texChannels & 3u]);
    roughness = clamp(roughness, 0.045, 1.0);
    // Geometric specular anti-aliasing (Kaplanyan/Tokuyoshi): widen the lobe where the surface curves faster
    // than a pixel can resolve -> no sparkling highlights. Measured on the geometric normal: normal-map detail
    // is already accounted for by Toksvig, counting it twice made every bumpy surface look too rough.
    vec3 dndx = dFdx(Ngeo), dndy = dFdy(Ngeo);
    float variance = 0.25 * (dot(dndx, dndx) + dot(dndy, dndy));
    float a = roughness * roughness;
    float a2 = clamp(a * a + min(2.0 * variance, 0.18) + min(toksvigVariance, 0.5), 0.0, 1.0);
    roughness = sqrt(sqrt(a2));

    vec3 base = inst.baseColor.rgb;
    if (inst.texBase >= 0) base *= sampleTex(inst.texBase, uv).rgb;
    vec3 emission = inst.emission;
    if (inst.texEmission >= 0) emission *= sampleTex(inst.texEmission, uv).rgb;
    float metallic = inst.metallic;
    if (inst.texMetal >= 0) metallic = sampleTex(inst.texMetal, uv)[(inst.texChannels >> 2) & 3u];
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
    outEmission = vec4(emission, (inst.flags & INST_EMITTER_LIGHT) != 0u ? 0.0 : 1.0);  // a = 0: light source
}
