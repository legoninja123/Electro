#ifndef LIGHTS_GLSL
#define LIGHTS_GLSL
// Local lights (point / spot / area) and their shadows from the shadow atlas.
// The including shader must declare:
//   - push constant block `pcs` with members `frame` (FrameRef), `lights` (LightRef), `shadowViews` (ShadowViewRef)
//   - `uniform sampler2DShadow uShadowAtlas;`

#define LIGHT_POINT 0u
#define LIGHT_SPOT  1u
#define LIGHT_AREA  2u

// Smooth window (UE4 style) so every light has a finite range without a visible edge.
float lightAttenuation(float d, float range) {
    float r = d / range;
    float w = clamp(1.0 - r * r * r * r, 0.0, 1.0);
    return w * w / max(d * d, 1e-4);
}

// Irradiance arriving at P per unit cosine (W/m^2), and the direction towards the light.
vec3 localLightIrradiance(Light l, vec3 P, out vec3 Ldir, out float dist) {
    vec3 v = l.position - P;
    dist = length(v);
    Ldir = v / max(dist, 1e-6);
    if (dist >= l.range) return vec3(0.0);
    float shape = 1.0;
    if (l.type == LIGHT_SPOT) {
        float c = dot(-Ldir, l.direction);
        shape = smoothstep(0.0, 1.0, (c - l.spotCos) / max(l.spotBlend, 1e-4));
    } else if (l.type == LIGHT_AREA) {
        shape = max(dot(-Ldir, l.direction), 0.0);  // lambertian emitter, one-sided
    }
    return l.intensity * (shape * lightAttenuation(dist, l.range));
}

// Shadow factor (1 = lit). taps: 1 = single bilinear compare, 2 = 2x2, 3 = 3x3 (softer).
float localShadow(Light l, vec3 P, vec3 N, float dist, int taps) {
    if (l.shadowIndex < 0) return 1.0;
    int face = 0;
    if (l.type == LIGHT_POINT) {
        vec3 v = P - l.position, a = abs(v);
        face = (a.x >= a.y && a.x >= a.z) ? (v.x > 0.0 ? 0 : 1) : (a.y >= a.z ? (v.y > 0.0 ? 2 : 3) : (v.z > 0.0 ? 4 : 5));
    }
    ShadowView sv = pcs.shadowViews.v[l.shadowIndex + face];
    // Normal offset scaled by the world size of one shadow texel at this distance.
    vec3 Pb = P + N * (dist * sv.rect.w * 1.5);
    vec4 c = sv.viewProj * vec4(Pb, 1.0);
    if (c.w <= 1e-5) return 1.0;
    vec3 ndc = c.xyz / c.w;
    if (any(greaterThan(abs(ndc.xy), vec2(1.0))) || ndc.z > 1.0) return 1.0;
    vec2 atlasTexel = 1.0 / vec2(textureSize(uShadowAtlas, 0));
    vec2 lo = sv.rect.xy + atlasTexel, hi = sv.rect.xy + sv.rect.zz - atlasTexel;
    vec2 uv = sv.rect.xy + (ndc.xy * 0.5 + 0.5) * sv.rect.z;
    if (taps <= 1) return texture(uShadowAtlas, vec3(clamp(uv, lo, hi), ndc.z));
    float sum = 0.0;
    float n = 0.0;
    float off = taps == 2 ? 0.5 : 1.0;
    for (int y = 0; y < taps; y++)
        for (int x = 0; x < taps; x++) {
            vec2 o = (vec2(x, y) - (float(taps) - 1.0) * 0.5) * atlasTexel * (taps == 2 ? 1.0 : off) * 1.25;
            sum += texture(uShadowAtlas, vec3(clamp(uv + o, lo, hi), ndc.z));
            n += 1.0;
        }
    return sum / n;
}
#endif
