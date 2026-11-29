#ifndef COMMON_GLSL
#define COMMON_GLSL

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#define INST_MIRRORED     1u
#define INST_NONUNIFORM   2u
#define INST_DOUBLE_SIDED 4u
#define INST_TRANSPARENT  8u
#define INST_ALPHA_TEX    16u
#define INST_ALPHA_CLIP   32u
#define INST_NORMAL_FLIP_Y 64u
#define INST_EMITTER_LIGHT 128u  // emission handled by LTC rectangle lights

#define VIEW_ORTHO        1u
#define VIEW_SHADOW       2u
#define VIEW_SINGLE_SIDED 4u   // treat every caster as single-sided (closed meshes)
#define VIEW_EARLY        8u   // occlusion pass 1: draw what was visible last frame
#define VIEW_LATE         16u  // occlusion pass 2: test against the Hi-Z, draw the newly visible
#define VIEW_VOXEL        32u
#define VIEW_BACKFACES    64u  // draw only faces turned away from the camera (glass thickness pass)  // voxelization: box culling, own LOD, no backface / small-triangle culling

#define FRAME_ORTHO       1u
#define FRAME_SHADOWS     2u
#define FRAME_AO          4u
#define FRAME_LOD         8u
#define GI_DIFFUSE        1u
#define GI_SPECULAR       2u
#define GI_SSR            4u
#define GI_MULTIBOUNCE    8u

#define DEBUG_LIT       0u
#define DEBUG_MESHLETS  1u
#define DEBUG_NORMALS   2u
#define DEBUG_BASECOLOR 3u
#define DEBUG_AO        4u
#define DEBUG_SHADOWS   5u
#define DEBUG_LIGHTING  6u
#define DEBUG_CASCADES  7u
#define DEBUG_LOD       8u
#define DEBUG_GI        9u
#define DEBUG_VOXELS    10u

#define NUM_CASCADES 4

// All layouts mirror the C++ structs (scalar block layout).
struct FrameData {
    mat4 viewProj;               // jittered
    mat4 viewProjNoJitter;
    mat4 prevViewProjNoJitter;
    mat4 invViewProj;            // inverse of jittered
    mat4 shadowMatrices[NUM_CASCADES];
    vec4 cascadeSplits;          // view depth where each cascade ends
    vec4 cascadeTexel;           // world size of one shadow texel per cascade
    vec3 camPos;       float exposure;
    vec3 camForward;   uint flags;
    vec3 sunDir;       float sunIntensity;
    vec3 sunColor;     uint debugMode;
    vec3 worldColor;   float iblIntensity;
    vec2 resolution;   uint taskDispatchX; uint taskCount;
    float shadowSoftness; float shadowBias; float aoRadius; float aoStrength;
    uint frameIndex;   float projScale; float envMips; float shadowMapSize;
    vec3 lodCamPos;    float lodScale;      // LOD is always chosen from the main camera
    float lodThreshold; float znear; float lodBias; float contactShadows;  // lodBias: texture mip bias (temporal upscaling)
    uint voxLevels;    float voxPad0; float voxPad1; float voxPad2;  // number of GI clipmap levels
    float voxelRes;    float giIntensity; uint giFlags; float ssrMaxRoughness;
    float hdriStrength; float hdriRotation; uint hdriEnabled; float sunTanHalfAngle;
    uint lightCount;   uint fogCount; float fogNear; float fogFar;
    vec4 fogMin[4];    // xyz = box min, w = density (extinction per meter)
    vec4 fogMax[4];    // xyz = box max, w = anisotropy
    vec4 fogColor[4];  // rgb = scattering colour
    vec3 fogGrid;      float pad3;
    vec4 voxLevel[4];  // GI clipmap levels: xyz = min corner, w = extent (where the stored data is)
    vec4 voxPrev[4];   // the same before this frame's updates (multi-bounce reads last frame's radiance)
};

struct Light {
    vec3 position;  float range;
    vec3 direction; uint type;      // direction the light points (spot / area)
    vec3 intensity; float radius;   // W/sr (already includes colour and power)
    float spotCos;  float spotBlend;
    vec2 areaSize;
    int shadowIndex; uint flags; float pad0; float pad1;
};
struct ShadowView {
    mat4 viewProj;
    vec4 rect;    // atlas offset uv, atlas scale, world texel size per meter of distance
    vec4 params;  // near, far, light radius (world, 0 = hard), unused
};
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer LightRef      { Light l[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer ShadowViewRef { ShadowView v[]; };

// Blender's equirectangular mapping (Z up), with the world's Z rotation applied.
vec2 equirectUV(vec3 d, float rotation) {
    float c = cos(rotation), s = sin(rotation);
    d = vec3(c * d.x - s * d.y, s * d.x + c * d.y, d.z);
    return vec2(-atan(d.y, d.x) / (2.0 * 3.14159265359) + 0.5, atan(d.z, length(d.xy)) / 3.14159265359 + 0.5);
}

struct ViewData {
    mat4 viewProj;
    mat4 view;
    vec4 frustum[5];
    vec3 camPos;  uint flags;
    vec3 viewDir; float p00;
    vec2 resolution; float p11; float znear;
    vec2 hzbSize; float pad0; float pad1;
    uint taskCount; uint taskDispatchX; float pad2; float pad3;  // non-zero: this view draws its own task list
};

struct Vertex { vec3 pos; vec3 nrm; vec2 uv; };

struct Meshlet {
    vec3 center;  float radius;
    vec3 coneApex; float coneCutoff;
    vec3 coneAxis; uint vertexOffset;
    uint triangleOffset;
    uint counts;   // vertexCount | triangleCount << 8 | lodLevel << 16
    vec4 selfSphere;   float selfError;
    vec4 parentSphere; float parentError;
};

struct MeshInfo {
    uint64_t vertices;
    uint64_t meshletVertices;
    uint64_t meshletTriangles;
    uint64_t meshlets;
    uint meshletCount;
    uint triangleCount;
};

struct Instance {
    mat4 model;
    mat4 prevModel;
    mat3 normalMatrix;
    vec4 baseColor;
    float metallic;
    float roughness;
    uint meshIndex;
    float maxScale;
    vec3 emission;
    uint flags;
    vec4 boundsSphere;  // world space
    int texBase; int texMetal; int texRough; int texNormal; int texEmission;
    uint texChannels;   // roughness channel bits 0-1, metallic channel bits 2-3
    float normalStrength;
    float transmission; // 0 = opaque, 1 = glass
    float ior;
    float alphaCutoff;  // alpha clip threshold (0 = none)
    vec4 roughRemap;    // roughness texture through a Color Ramp: pos0, pos1, value0, value1
    vec4 uvTransform;   // Mapping node: uv * xy + zw
    int texAlpha;       // alpha texture (-1: constant baseColor.a)
    uint alphaChannel;
};
// Blender material helpers
vec2 materialUV(Instance inst, vec2 uv) { return uv * inst.uvTransform.xy + inst.uvTransform.zw; }
float remapRoughness(Instance inst, float r) {
    vec4 m = inst.roughRemap;
    return mix(m.z, m.w, clamp((r - m.x) / max(m.y - m.x, 1e-5), 0.0, 1.0));
}

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer FrameRef    { FrameData f; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer ViewRef     { ViewData v; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer MeshRef     { MeshInfo m[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer InstanceRef { Instance i[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer TaskRef     { uvec2 t[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer StatsRef             { uint meshlets; uint triangles; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer VertexRef   { Vertex v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer UintRef     { uint u[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer MeshletRef  { Meshlet m[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer VisibilityRef        { uint bits[]; };

#ifndef NO_DRAW_PUSH
layout(push_constant, scalar) uniform DrawPush {
    FrameRef frame;
    ViewRef view;
    MeshRef meshes;
    InstanceRef instances;
    TaskRef tasks;
    StatsRef stats;
    VisibilityRef visibility;
} pc;
#endif

#define MESHLETS_PER_TASK 32

struct TaskPayload {
    uint instance;
    uint meshlets[MESHLETS_PER_TASK];
};

vec2 octEncode(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    vec2 p = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    return p * 0.5 + 0.5;
}
vec3 octDecode(vec2 e) {
    e = e * 2.0 - 1.0;
    vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = max(-n.z, 0.0);
    n.x += n.x >= 0.0 ? -t : t;
    n.y += n.y >= 0.0 ? -t : t;
    return normalize(n);
}
// Shared-exponent HDR colour in 32 bits (orderable for atomicMax).
uint encodeRGB9E5(vec3 c) {
    const float maxV = 65408.0;
    c = clamp(c, 0.0, maxV);
    float m = max(c.r, max(c.g, c.b));
    int e = max(-16, int(floor(log2(max(m, 1e-20))))) + 1 + 15;
    e = clamp(e, 0, 31);
    float scale = exp2(float(e - 15 - 9));
    uvec3 q = uvec3(round(c / scale));
    if (any(greaterThan(q, uvec3(511)))) { e++; scale *= 2.0; q = uvec3(round(c / scale)); }
    return (uint(e) << 27) | (min(q.b, 511u) << 18) | (min(q.g, 511u) << 9) | min(q.r, 511u);
}
vec3 decodeRGB9E5(uint v) {
    float scale = exp2(float(int(v >> 27) - 15 - 9));
    return vec3(float(v & 511u), float((v >> 9) & 511u), float((v >> 18) & 511u)) * scale;
}

// Projected LOD error (fraction of screen height) of a bounds sphere, world space.
float lodError(vec3 center, float radius, float error, float lodScale, vec3 camPos, float znear, bool ortho) {
    if (ortho) return error * lodScale;
    float d = max(length(center - camPos) - radius, znear);
    return error / d * lodScale;
}

#endif
