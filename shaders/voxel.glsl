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

// Texture coordinate and mip of level k around P for a footprint of diam meters.
// mipOffset = first mip present in the bound view.
vec4 voxCoord(int k, vec3 P, float diam, float mipOffset) {
    vec4 l = VOX_LV(k);
    float vs = l.w / VOX_RES;
    float mip = clamp(log2(max(diam / vs, 1.0)), mipOffset, log2(VOX_RES));
    vec3 rel = (P - l.xyz) / l.w;
    // Keep the trilinear footprint inside this level's slab (no bleeding between stacked levels).
    float h = 0.5 * exp2(ceil(mip)) / VOX_RES;
    rel.z = clamp(rel.z, h, 1.0 - h);
    return vec4(rel.xy, (float(k) + rel.z) / float(VOX_COUNT), mip - mipOffset);
}

// Prefiltered radiance (rgb, premultiplied by occupancy) + occupancy (a) of level k around P.
vec4 voxSampleLevel(sampler3D tex, int k, vec3 P, float diam, float mipOffset) {
    vec4 c = voxCoord(k, P, diam, mipOffset);
    return textureLod(tex, c.xyz, c.w);
}

// Same, picking the level from the footprint; a < 0: P is outside every level.
vec4 voxSample(sampler3D tex, vec3 P, float diam, float mipOffset) {
    float vs0 = VOX_LV(0).w / VOX_RES;
    int kd = clamp(int(log2(max(diam / vs0, 1.0))), 0, VOX_COUNT - 1);
    int k = voxLevelAt(P, diam * 0.5, kd);
    if (k < 0) return vec4(0.0, 0.0, 0.0, -1.0);
    return voxSampleLevel(tex, k, P, diam, mipOffset);
}

// Directional visibility of the surfaces in a voxel footprint seen along `dir`. The normal volume holds the
// occupancy-weighted average surface orientation (sign-free: emitters and thin walls are two-sided). A surface
// seen face-on counts fully, one seen edge-on not at all: a glowing panel no longer lights the surfaces beside
// it in its own plane, and a floor no longer lights the floor next to it. Where orientations in the footprint
// disagree (corners, clutter, coarse mips) the average shrinks and this falls back to isotropic.
float voxFacing(vec4 n, vec3 dir) {
    vec3 a = n.xyz / max(n.w, 1e-3);
    float len = clamp(length(a), 0.0, 1.0);
    return mix(1.0, abs(dot(dir, a / max(len, 1e-4))), len);
}

// Front-to-back cone march. rgb = gathered radiance, a = occlusion. The minimum footprint is the voxel size
// of the level the sample lies in, so a cone takes fine steps near the camera and long ones far away.
// The level only ever gets coarser along a cone (one short search per step).
// recvPos / recvN: the receiving surface (recvN = 0: none). Voxels are about one voxel thick, and a wide cone's
// footprint reaches down to the receiver's own plane, so content lying in that plane (the surface itself,
// a light panel flush with it) would light or shadow it -- physically it is seen exactly edge-on. Content near
// the receiver's plane AND oriented like it is therefore ignored; walls beside it or a ceiling above are not.
vec4 voxConeTrace(sampler3D tex, sampler3D ntex, vec3 origin, vec3 recvPos, vec3 recvN, vec3 dir,
                  float aperture, float startDist, float maxDist, int maxSteps, float stepScale, float mipOffset,
                  int directionalSteps) {  // steps that use the orientation volume (leaks happen near the surface)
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
        if (i < directionalSteps && s.a > 0.0) {  // costs one more fetch per step
            vec4 c = voxCoord(k, P, diam, mipOffset);
            vec4 nv = textureLod(ntex, c.xyz, c.w);
            s.rgb *= voxFacing(nv, dir);
            if (dot(recvN, recvN) > 0.5) {
                vec3 a = nv.xyz / max(nv.w, 1e-3);
                float parallel = clamp(abs(dot(a, recvN)), 0.0, 1.0);  // includes the length: mixed content -> less
                float h = dot(P - recvPos, recvN);                      // sample height above the receiver's plane
                float support = diam + vs0 * exp2(float(k));            // footprint + voxel thickness
                float nearPlane = 1.0 - smoothstep(0.5 * support, 1.5 * support, h);
                s *= 1.0 - parallel * nearPlane;
            }
        }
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
