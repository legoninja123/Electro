#ifndef COMMON_GLSL
#define COMMON_GLSL

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#define INST_MIRRORED     1u
#define INST_NONUNIFORM   2u
#define INST_DOUBLE_SIDED 4u

#define VIEW_ORTHO        1u
#define VIEW_SHADOW       2u
#define VIEW_SINGLE_SIDED 4u   // treat every caster as single-sided (closed meshes)

#define FRAME_ORTHO       1u
#define FRAME_SHADOWS     2u
#define FRAME_AO          4u

#define DEBUG_LIT       0u
#define DEBUG_MESHLETS  1u
#define DEBUG_NORMALS   2u
#define DEBUG_BASECOLOR 3u
#define DEBUG_AO        4u
#define DEBUG_SHADOWS   5u
#define DEBUG_LIGHTING  6u
#define DEBUG_CASCADES  7u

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
};

struct ViewData {
    mat4 viewProj;
    vec4 frustum[5];
    vec3 camPos;  uint flags;
    vec3 viewDir; float pad0;
    vec2 resolution; vec2 pad1;
};

struct Vertex { vec3 pos; vec3 nrm; };

struct Meshlet {
    vec3 center;  float radius;
    vec3 coneApex; float coneCutoff;
    vec3 coneAxis; uint vertexOffset;
    uint triangleOffset;
    uint counts;   // vertexCount | triangleCount << 8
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
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer FrameRef    { FrameData f; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer ViewRef     { ViewData v; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer MeshRef     { MeshInfo m[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer InstanceRef { Instance i[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer TaskRef     { uvec2 t[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer StatsRef             { uint meshlets; uint triangles; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer VertexRef   { Vertex v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer UintRef     { uint u[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer MeshletRef  { Meshlet m[]; };

#ifndef NO_DRAW_PUSH
layout(push_constant, scalar) uniform DrawPush {
    FrameRef frame;
    ViewRef view;
    MeshRef meshes;
    InstanceRef instances;
    TaskRef tasks;
    StatsRef stats;
} pc;
#endif

#define MESHLETS_PER_TASK 32

struct TaskPayload {
    uint instance;
    uint meshlets[MESHLETS_PER_TASK];
};

#endif
