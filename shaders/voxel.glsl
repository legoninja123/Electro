// GI clipmap: VOX_LEVELS nested voxel volumes around the camera, each twice the size of the previous
// one (same resolution), stacked along Z in one mipmapped 3D texture: level k occupies
// z in [k / levels, (k + 1) / levels). Fine voxels near the camera, coarse ones far away.
//
// The including shader defines VOX_LV(k) (vec4: level min corner, extent), VOX_COUNT (int) and VOX_RES
// (float). Level boxes are read from the frame buffer on use (indexing a local array with a run-time
// index would spill it to slow local memory).
#ifndef VOXEL_GLSL
#define VOXEL_GLSL

#define VOX_LEVELS 4

// Finest level (starting at `first`) that contains P with `margin` to spare; -1 if none.
int voxLevelAt(vec3 P, float margin, int first) {
    for (int k = first; k < VOX_COUNT; k++) {
        vec4 l = VOX_LV(k);
        vec3 rel = P - l.xyz;
        if (min(rel.x, min(rel.y, rel.z)) > margin && max(rel.x, max(rel.y, rel.z)) < l.w - margin) return k;
    }
    return -1;
}

// Prefiltered radiance (rgb, premultiplied by occupancy) + occupancy (a) of level k around P, footprint diam.
// mipOffset = first mip present in the bound view.
vec4 voxSampleLevel(sampler3D tex, int k, vec3 P, float diam, float mipOffset) {
    vec4 l = VOX_LV(k);
    float vs = l.w / VOX_RES;
    float mip = clamp(log2(max(diam / vs, 1.0)), mipOffset, log2(VOX_RES));
    vec3 rel = (P - l.xyz) / l.w;
    // Keep the trilinear footprint inside this level's slab (no bleeding between stacked levels).
    float h = 0.5 * exp2(ceil(mip)) / VOX_RES;
    rel.z = clamp(rel.z, h, 1.0 - h);
    return textureLod(tex, vec3(rel.xy, (float(k) + rel.z) / float(VOX_COUNT)), mip - mipOffset);
}

// Same, picking the level from the footprint; a < 0: P is outside every level.
vec4 voxSample(sampler3D tex, vec3 P, float diam, float mipOffset) {
    float vs0 = VOX_LV(0).w / VOX_RES;
    int kd = clamp(int(log2(max(diam / vs0, 1.0))), 0, VOX_COUNT - 1);
    int k = voxLevelAt(P, diam * 0.5, kd);
    if (k < 0) return vec4(0.0, 0.0, 0.0, -1.0);
    return voxSampleLevel(tex, k, P, diam, mipOffset);
}

// Front-to-back cone march. rgb = gathered radiance, a = occlusion. The minimum footprint is the voxel size
// of the level the sample lies in, so a cone takes fine steps near the camera and long ones far away.
// The level only ever gets coarser along a cone (one short search per step).
vec4 voxConeTrace(sampler3D tex, vec3 origin, vec3 dir, float aperture, float startDist, float maxDist, int maxSteps,
                  float stepScale, float mipOffset) {
    float vs0 = VOX_LV(0).w / VOX_RES;
    vec3 col = vec3(0.0);
    float occ = 0.0;
    float dist = startDist;
    int k = 0;
    for (int i = 0; i < maxSteps && dist < maxDist && occ < 0.97; i++) {
        vec3 P = origin + dir * dist;
        float diam = max(vs0 * exp2(float(k) + mipOffset), 2.0 * aperture * dist);
        int kd = min(int(log2(max(diam / vs0, 1.0))), VOX_COUNT - 1);
        k = voxLevelAt(P, diam * 0.5, max(k, kd));
        if (k < 0) break;
        diam = max(diam, vs0 * exp2(float(k) + mipOffset));
        vec4 s = voxSampleLevel(tex, k, P, diam, mipOffset);
        col += (1.0 - occ) * s.rgb;
        occ += (1.0 - occ) * s.a;
        dist += diam * stepScale;
    }
    return vec4(col, occ);
}

// How much the clipmap can be trusted at P (fades out at the border of the coarsest level).
float voxCoverage(vec3 P) {
    vec4 l = VOX_LV(VOX_COUNT - 1);
    vec3 rel = (P - l.xyz) / l.w;
    vec3 edge = min(rel, 1.0 - rel);
    return clamp(min(edge.x, min(edge.y, edge.z)) * 8.0, 0.0, 1.0);
}

#endif
