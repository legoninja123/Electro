#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#define NO_DRAW_PUSH
#include "common.glsl"

// Forward shading of transparent surfaces (drawn back to front after the opaque scene is lit).
//
// Glass (transmission > 0), like a ray tracer but in screen space:
//  - refraction: the view ray bends entering the surface (Snell, IOR), travels through the object until it
//    crosses the object's back faces (thickness pass), bends again leaving it (total internal reflection
//    included) and is traced against the opaque depth buffer; the scene colour there is what you see.
//    Thin / open surfaces (window panes) shift nothing, like real thin glass. Rough glass reads blurrier
//    mips (frosted). Rays leaving the screen continue through the voxel GI volume, then the sky.
//  - reflection: traced against the depth buffer as well, voxel cone + sky as fallback.
//  - Fresnel (dielectric, from the IOR) balances the two; sun / lights add sharp highlights with shadows;
//    the base colour tints the transmitted light.
// Alpha-blended surfaces (alpha < 1, no transmission) are lit normally and blended over the scene.
layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec4 vCurClip;
layout(location = 3) in vec4 vPrevClip;
layout(location = 4) flat in uint vInstance;
layout(location = 7) in vec2 vUV;

layout(set = 0, binding = 1) uniform sampler2D uSceneColor;   // lit opaque scene, mipmapped
layout(set = 0, binding = 2) uniform sampler2D uOpaqueDepth;  // its depth (R32F copy)
layout(set = 0, binding = 3) uniform sampler2D uBackDepth;    // nearest back faces of transparent objects
layout(set = 0, binding = 4) uniform sampler2D uBackNormal;
layout(set = 0, binding = 5) uniform samplerCube uEnvSpec;
layout(set = 0, binding = 6) uniform sampler3D uRadiance;
layout(set = 0, binding = 7) uniform sampler2DArrayShadow uShadow;
layout(set = 0, binding = 8) uniform sampler2DShadow uShadowAtlas;
layout(set = 0, binding = 9) uniform sampler3D uFog;
layout(set = 0, binding = 10) uniform sampler3D uVoxNormal;
layout(set = 1, binding = 0) uniform sampler2D uTextures[];

layout(push_constant, scalar) uniform GlassPush {
    FrameRef frame;
    ViewRef view;
    MeshRef meshes;
    InstanceRef instances;
    TaskRef tasks;
    StatsRef stats;
    VisibilityRef visibility;
    LightRef lights;
    ShadowViewRef shadowViews;
} pc;
#define pcs pc

layout(location = 0) out vec4 outColor;     // premultiplied by nothing: blended with src alpha
layout(location = 1) out vec4 outVelocity;  // rg = velocity, a = blend weight

const float PI = 3.14159265359;
#define VOX_LV(k) pc.frame.f.voxLevel[k]
#define VOX_COUNT int(pc.frame.f.voxLevels)
#define VOX_RES pc.frame.f.voxelRes
#include "voxel.glsl"
#include "lights.glsl"
#include "gi_common.glsl"

vec4 sampleTex(int slot, vec2 uv) { return texture(uTextures[nonuniformEXT(slot)], uv, pc.frame.f.lodBias); }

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

// ------------------------------------------------------------------ screen space helpers
vec3 reconstruct(vec2 uv, float d) {
    vec4 h = pc.frame.f.invViewProj * vec4(uv * 2.0 - 1.0, d, 1.0);
    return h.xyz / h.w;
}
float viewDepthOf(vec2 uv, float d) {
    if ((pc.frame.f.flags & FRAME_ORTHO) == 0u) return pc.frame.f.znear / max(d, 1e-9);  // reverse-Z infinite
    return dot(reconstruct(uv, d) - pc.frame.f.camPos, pc.frame.f.camForward);
}
float viewDepthW(vec3 X) { return dot(X - pc.frame.f.camPos, pc.frame.f.camForward); }

// March a ray against a reverse-Z depth buffer. Returns (uv, t) of the first crossing, uv.x < 0 = none.
// solid: every crossing counts (the back faces of the glass object); otherwise a thickness test lets rays
// pass behind thin foreground objects.
vec3 traceDepth(sampler2D depthTex, vec3 O, vec3 D, float maxDist, bool solid) {
    float minZ = viewDepthW(O) - 0.01;
    const int N = 40;
    const float growth = 1.07;
    float stepT = maxDist * (growth - 1.0) / (pow(growth, float(N)) - 1.0);
    float t = 0.0, prevT = 0.0;
    for (int i = 0; i < N; i++) {
        prevT = t;
        t += stepT;
        stepT *= growth;
        vec3 X = O + D * t;
        vec4 c = pc.frame.f.viewProj * vec4(X, 1.0);
        if (c.w <= 1e-5) break;
        vec2 uv = c.xy / c.w * 0.5 + 0.5;
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) break;
        float sd = textureLod(depthTex, uv, 0.0).r;
        if (sd <= 0.0) continue;  // nothing there (sky)
        float sceneZ = viewDepthOf(uv, sd);
        if (sceneZ < minZ) continue;  // a surface in front of where the ray started (another object)
        float diff = viewDepthW(X) - sceneZ;
        if (diff > 0.0 && (solid || diff < max(stepT * 3.0, 0.1))) {
            // Binary refinement between the last point in front and the first behind.
            float a = prevT, b = t;
            for (int j = 0; j < 6; j++) {
                float m = 0.5 * (a + b);
                vec3 Xm = O + D * m;
                vec4 cm = pc.frame.f.viewProj * vec4(Xm, 1.0);
                vec2 um = cm.xy / cm.w * 0.5 + 0.5;
                float dm = textureLod(depthTex, um, 0.0).r;
                if (dm > 0.0 && viewDepthW(Xm) > viewDepthOf(um, dm)) b = m; else a = m;
            }
            vec4 cb = pc.frame.f.viewProj * vec4(O + D * b, 1.0);
            return vec3(cb.xy / cb.w * 0.5 + 0.5, b);
        }
    }
    return vec3(-1.0);
}

// Radiance arriving along a ray from X: screen-space hit in the opaque scene (blurred by roughness),
// else the voxel GI volume, else the sky.
vec3 traceScene(vec3 X, vec3 D, float roughness, float maxDist) {
    vec3 hit = traceDepth(uOpaqueDepth, X, D, maxDist, false);
    float pxPerMeter = pc.frame.f.projScale / max(viewDepthW(X), 0.05);
    if (hit.x >= 0.0) {
        // Edge fade: avoid a hard switch where the hit leaves the screen.
        vec2 e = min(hit.xy, 1.0 - hit.xy);
        float fade = clamp(min(e.x, e.y) * 20.0, 0.0, 1.0);
        float blurPx = roughness * roughness * hit.z * pxPerMeter;
        vec3 c = textureLod(uSceneColor, hit.xy, clamp(log2(max(blurPx, 1.0)), 0.0, 6.0)).rgb;
        if (fade >= 1.0) return c;
        vec3 sky = textureLod(uEnvSpec, D, roughness * (pc.frame.f.envMips - 1.0)).rgb * pc.frame.f.iblIntensity;
        return mix(sky, c, fade);
    }
    vec3 sky = textureLod(uEnvSpec, D, roughness * (pc.frame.f.envMips - 1.0)).rgb * pc.frame.f.iblIntensity;
    if ((pc.frame.f.giFlags & (GI_DIFFUSE | GI_SPECULAR)) != 0u && voxCoverage(X) > 0.0) {
        float vs = voxelSizeW();
        vec4 v = voxConeTrace(uRadiance, uVoxNormal, X + D * vs, X, vec3(0.0), D, max(roughness * roughness, 0.03), vs,
                              VOX_LV(VOX_COUNT - 1).w * 0.25, 40, 0.75, 0.0, true);
        return v.rgb * pc.frame.f.giIntensity + (1.0 - v.a) * sky;
    }
    return sky;
}

// Rough (frosted) glass scatters light over a cone: several rays spread by the roughness, averaged. A fixed
// per-pixel rotation (no change over time: nothing to flicker); the mip blur smooths what is left.
vec3 roughTrace(vec3 X, vec3 D, float roughness, float maxDist) {
    if (roughness < 0.08) return traceScene(X, D, roughness, maxDist);
    vec3 up = abs(D.z) < 0.999 ? vec3(0, 0, 1) : vec3(1, 0, 0);
    vec3 T = normalize(cross(up, D)), B = cross(D, T);
    float spread = roughness * roughness * 1.5;
    float rot = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 4; i++) {
        float ang = rot + float(i) * 1.5707963;
        float r = spread * sqrt((float(i) + 0.5) / 4.0);
        vec3 d = normalize(D + (T * cos(ang) + B * sin(ang)) * r);
        sum += traceScene(X, d, roughness * 0.7, maxDist);
    }
    return sum * 0.25;
}

// ------------------------------------------------------------------ lighting helpers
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
float sunShadow(vec3 P, vec3 N) {
    if ((pc.frame.f.flags & FRAME_SHADOWS) == 0u) return 1.0;
    float viewDepth = viewDepthW(P);
    vec4 splits = pc.frame.f.cascadeSplits;
    int c = 0;
    while (c < NUM_CASCADES - 1 && viewDepth > splits[c]) c++;
    if (viewDepth > splits[NUM_CASCADES - 1]) return 1.0;
    vec3 Po = P + N * pc.frame.f.cascadeTexel[c] * 1.5;
    vec4 sc = pc.frame.f.shadowMatrices[c] * vec4(Po, 1.0);
    vec2 uv = sc.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return 1.0;
    float t = 1.0 / pc.frame.f.shadowMapSize;
    float s = 0.0;
    for (int y = 0; y < 2; y++)
        for (int x = 0; x < 2; x++) s += texture(uShadow, vec4(uv + (vec2(x, y) - 0.5) * t, float(c), sc.z));
    return s * 0.25;
}
vec4 fogAt(vec2 uv, float D) {
    if (pc.frame.f.fogCount == 0u) return vec4(0.0, 0.0, 0.0, 1.0);
    float n = pc.frame.f.fogNear, f = pc.frame.f.fogFar;
    if (D <= n) return vec4(0.0, 0.0, 0.0, 1.0);
    float s = log(min(D, f) / n) / log(f / n) * pc.frame.f.fogGrid.z;
    return textureLod(uFog, vec3(uv, clamp((s - 0.5) / pc.frame.f.fogGrid.z, 0.0, 1.0)), 0.0);
}

void main() {
    vec2 cur = vCurClip.xy / vCurClip.w;
    vec2 prev = vPrevClip.xy / vPrevClip.w;
    vec2 velocity = (cur - prev) * 0.5;

    Instance inst = pc.instances.i[vInstance];
    vec2 uv = materialUV(inst, vUV);
    vec3 P = vWorldPos;
    bool ortho = (pc.frame.f.flags & FRAME_ORTHO) != 0u;
    vec3 V = ortho ? -pc.frame.f.camForward : normalize(pc.frame.f.camPos - P);
    float nlen = length(vNormal);
    vec3 N = nlen > 1e-8 ? vNormal / nlen : vec3(0.0, 0.0, 1.0);
    if (!gl_FrontFacing) N = -N;
    if (inst.texNormal >= 0) {
        vec3 tn = sampleTex(inst.texNormal, uv).xyz * 2.0 - 1.0;
        if ((inst.flags & INST_NORMAL_FLIP_Y) != 0u) tn.y = -tn.y;
        tn.xy *= inst.normalStrength;
        N = perturbNormal(N, P, uv, normalize(tn));
    }
    float NoV = dot(N, V);
    if (NoV < 0.02) { N = normalize(N + V * (0.02 - NoV)); NoV = dot(N, V); }

    vec4 baseTex = inst.texBase >= 0 ? sampleTex(inst.texBase, uv) : vec4(1.0);
    vec3 base = inst.baseColor.rgb * baseTex.rgb;
    float alpha = inst.baseColor.a * (inst.texAlpha >= 0 ? sampleTex(inst.texAlpha, uv)[inst.alphaChannel] : 1.0);
    float roughness = inst.roughness;
    if (inst.texRough >= 0) roughness = remapRoughness(inst, sampleTex(inst.texRough, uv)[inst.texChannels & 3u]);
    roughness = clamp(roughness, 0.02, 1.0);
    float a = max(roughness * roughness, 0.002);
    float transmission = inst.transmission;
    float ior = max(inst.ior, 1.0001);
    vec3 emission = inst.emission;
    if (inst.texEmission >= 0) emission *= sampleTex(inst.texEmission, uv).rgb;

    // Dielectric Fresnel from the IOR (Schlick), roughness-aware.
    float f0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
    float F = f0 + (max(1.0 - roughness, f0) - f0) * pow(1.0 - clamp(NoV, 0.0, 1.0), 5.0);

    float camDist = length(pc.frame.f.camPos - P);
    float traceDist = clamp(camDist * 3.0, 10.0, 300.0);

    // ---- reflection
    vec3 R = reflect(-V, N);
    vec3 reflection = traceScene(P + N * 0.01, R, roughness, traceDist);

    // ---- direct light: specular highlights (and diffuse for the non-transmitted part)
    vec3 spec = vec3(0.0), diffuse = vec3(0.0);
    {
        vec3 L = -pc.frame.f.sunDir;
        float NoL = clamp(dot(N, L), 0.0, 1.0);
        if (NoL > 0.0 && pc.frame.f.sunIntensity > 0.0) {
            vec3 radiance = pc.frame.f.sunColor * pc.frame.f.sunIntensity * sunShadow(P, N);
            vec3 H = normalize(V + L);
            float s = D_GGX(clamp(dot(N, H), 0.0, 1.0), a) * V_SmithGGXCorrelated(max(NoV, 1e-4), NoL, a);
            spec += radiance * s * F * NoL;
            diffuse += radiance * NoL / PI;
        }
        for (uint i = 0u; i < pc.frame.f.lightCount; i++) {
            Light l = pc.lights.l[i];
            vec3 Ll;
            float dist;
            vec3 E = localLightIrradiance(l, P, Ll, dist);
            float nl = clamp(dot(N, Ll), 0.0, 1.0);
            if (nl <= 0.0 || max(E.r, max(E.g, E.b)) <= 0.0) continue;
            float sh = localShadow(l, P, N, dist, 4);
            vec3 Hl = normalize(V + Ll);
            float aL = clamp(a + l.radius / (2.0 * max(dist, 1e-3)), 0.0, 1.0);
            float s = D_GGX(clamp(dot(N, Hl), 0.0, 1.0), aL) * V_SmithGGXCorrelated(max(NoV, 1e-4), nl, aL);
            spec += E * sh * s * F * nl;
            diffuse += E * sh * nl / PI;
        }
    }

    vec3 color;
    float outAlpha;
    if (transmission > 0.0) {
        // ---- refraction through the object
        vec3 T1 = refract(-V, N, 1.0 / ior);
        if (dot(T1, T1) < 1e-6) T1 = -V;
        vec3 exitPos = P, T2 = -V;  // thin surface: the two refractions cancel out
        float objSize = max(inst.boundsSphere.w * 2.0, 0.01);
        vec3 back = traceDepth(uBackDepth, P, T1, objSize, true);
        if (back.x >= 0.0) {
            exitPos = P + T1 * back.z;
            vec3 Nb = normalize(textureLod(uBackNormal, back.xy, 0.0).xyz);  // outward
            T2 = refract(T1, -Nb, ior);
            if (dot(T2, T2) < 1e-6) T2 = reflect(T1, -Nb);  // total internal reflection
        }
        vec3 refraction = roughTrace(exitPos + T2 * 0.01, T2, roughness, traceDist);
        // Base colour tints the light passing through (once per object, like Blender's Principled BSDF).
        vec3 transmitted = refraction * base;
        vec3 opaquePart = transmission < 0.999 ? base * (diffuse + diffuseGI(P, N)) : vec3(0.0);
        vec3 body = mix(opaquePart, transmitted, transmission);
        // Fog between the camera and the glass is already in the refracted image; add it to the rest.
        vec4 fog = fogAt(gl_FragCoord.xy / pc.frame.f.resolution, viewDepthW(P));
        vec3 surface = reflection * F + spec + emission;
        color = body * (1.0 - F) + surface * fog.a + (1.0 - transmission) * fog.rgb * (1.0 - F);
        outAlpha = alpha;
    } else {
        // ---- plain alpha-blended surface (decals, fabric, leaves with blending)
        vec3 irr = diffuseGI(P, N);
        vec3 lit = base * (diffuse + irr) * (1.0 - F) + reflection * F + spec + emission;
        vec4 fog = fogAt(gl_FragCoord.xy / pc.frame.f.resolution, viewDepthW(P));
        color = lit * fog.a + fog.rgb;
        outAlpha = alpha;
    }
    outColor = vec4(max(color, vec3(0.0)), outAlpha);
    outVelocity = vec4(velocity, 0.0, outAlpha);
}
