#ifndef COMMON_GLSL
#define COMMON_GLSL

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#define INST_MIRRORED     1u
#define INST_NONUNIFORM   2u
#define INST_DOUBLE_SIDED 4u

#define DEBUG_LIT      0u
#define DEBUG_MESHLETS 1u
#define DEBUG_NORMALS  2u

// All layouts mirror the C++ structs in scene.h / renderer.h (scalar block layout).
struct FrameData {
    mat4 viewProj;
    mat4 viewProjNoJitter;
    mat4 prevViewProjNoJitter;
    vec4 frustum[5];
    vec3 camPos;       float exposure;
    vec3 sunDir;       float sunIntensity;
    vec3 sunColor;     uint debugMode;
    vec3 ambientColor; uint taskCount;
    vec2 resolution;   uint taskDispatchX; uint cullFlags;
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
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer MeshRef     { MeshInfo m[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer InstanceRef { Instance i[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer TaskRef     { uvec2 t[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer StatsRef             { uint meshlets; uint triangles; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer VertexRef   { Vertex v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer UintRef     { uint u[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer MeshletRef  { Meshlet m[]; };

layout(push_constant, scalar) uniform DrawPush {
    FrameRef frame;
    MeshRef meshes;
    InstanceRef instances;
    TaskRef tasks;
    StatsRef stats;
} pc;

#define MESHLETS_PER_TASK 32

struct TaskPayload {
    uint instance;
    uint meshlets[MESHLETS_PER_TASK];
};

#endif
