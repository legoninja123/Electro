#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "common.glsl"

// Scene voxelization. Every fragment of the three axis-aligned projections writes its surface into
// the voxel it lies in. atomicMax makes the result independent of draw order (no flicker).
layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 4) flat in uint vInstance;
layout(location = 7) in vec2 vUV;
layout(set = 1, binding = 0) uniform sampler2D uTextures[];

layout(set = 0, binding = 1, r32ui) uniform coherent uimage3D uVoxAlbedo;
layout(set = 0, binding = 2, r32ui) uniform coherent uimage3D uVoxNormal;
layout(set = 0, binding = 3, r32ui) uniform coherent uimage3D uVoxEmission;

void main() {
    vec4 box = pc.view.v.frustum[0];  // clipmap level being voxelized: xyz = min, w = extent
    vec3 rel = (vWorldPos - box.xyz) / box.w;
    if (any(lessThan(rel, vec3(0.0))) || any(greaterThanEqual(rel, vec3(1.0)))) return;
    ivec3 v = ivec3(rel * pc.frame.f.voxelRes);
    Instance inst = pc.instances.i[vInstance];
    // Light that bounces diffusely: metals reflect mostly specularly, keep a little of their tint.
    vec3 base = inst.baseColor.rgb;
    if (inst.texBase >= 0) base *= textureLod(uTextures[nonuniformEXT(inst.texBase)], materialUV(inst, vUV), 5.0).rgb;
    vec3 albedo = base * mix(1.0, 0.35, clamp(inst.metallic, 0.0, 1.0));
    imageAtomicMax(uVoxAlbedo, v, packUnorm4x8(vec4(albedo, 1.0)));
    float nl = length(vNormal);
    vec3 n = nl > 1e-6 ? vNormal / nl : vec3(0.0, 0.0, 1.0);
    imageAtomicMax(uVoxNormal, v, packUnorm2x16(octEncode(n)));
    vec3 emission = (inst.flags & INST_EMITTER_LIGHT) != 0u ? vec3(0.0) : inst.emission;  // lit by LTC instead
    if (inst.texEmission >= 0) emission *= textureLod(uTextures[nonuniformEXT(inst.texEmission)], materialUV(inst, vUV), 5.0).rgb;
    if (any(greaterThan(emission, vec3(0.0)))) imageAtomicMax(uVoxEmission, v, encodeRGB9E5(emission));
}
