// Rectangle area lights with Linearly Transformed Cosines (Heitz, Dupuy, Hill, Neubelt 2016).
// The light polygon is transformed so the GGX lobe becomes a clamped cosine, where the integral over a polygon has
// an exact closed form (sum over its edges). No rays and no noise: the exact unshadowed light of the rectangle,
// diffuse (identity transform) and specular (fitted table, tools/ltc_fit.cpp). Needs uLtc (64x64 table).
#ifndef LTC_GLSL
#define LTC_GLSL

// Edge contribution of the form factor (normalised vertices on the unit sphere).
float ltcIntegrateEdge(vec3 v1, vec3 v2) {
    float x = clamp(dot(v1, v2), -0.9999, 0.9999);
    float y = abs(x);
    // Fitted theta / sin(theta) / (2 pi) (Hill & Heitz): already includes the form factor's 1 / (2 pi).
    float a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    float b = 3.4175940 + (4.1616724 + y) * y;
    float v = a / b;
    float thetaSinTheta = x > 0.0 ? v : 0.5 * inversesqrt(max(1.0 - x * x, 1e-7)) - v;
    return cross(v1, v2).z * thetaSinTheta;
}

// Integral of the (transformed) clamped cosine / pi over the quad, i.e. the form factor in LTC space.
// pts are relative to the shading point, already in the LTC frame.
float ltcPolygon(vec3 p0, vec3 p1, vec3 p2, vec3 p3) {
    float zmin = min(min(p0.z, p1.z), min(p2.z, p3.z)), zmax = max(max(p0.z, p1.z), max(p2.z, p3.z));
    if (zmax <= 0.0) return 0.0;  // entirely below the horizon
    if (zmin >= 0.0) {
        // Common case, entirely above the horizon: four edges, no clipping, nothing indexed dynamically.
        vec3 a = normalize(p0), b = normalize(p1), c = normalize(p2), d = normalize(p3);
        return abs(ltcIntegrateEdge(a, b) + ltcIntegrateEdge(b, c) + ltcIntegrateEdge(c, d) + ltcIntegrateEdge(d, a));
    }
    // Straddles the horizon: clip (Sutherland-Hodgman against z = 0), at most 5 vertices.
    vec3 L[5];
    int n = 0;
    vec3 q[4] = vec3[](p0, p1, p2, p3);
    for (int i = 0; i < 4; i++) {
        vec3 a = q[i], b = q[(i + 1) & 3];
        if (a.z >= 0.0) L[n++] = a;
        if ((a.z >= 0.0) != (b.z >= 0.0)) L[n++] = mix(a, b, a.z / (a.z - b.z));
    }
    if (n < 3) return 0.0;
    float sum = 0.0;
    vec3 first = normalize(L[0]), prev = first;
    for (int i = 1; i < 5; i++) {
        if (i >= n) break;
        vec3 cur = normalize(L[i]);
        sum += ltcIntegrateEdge(prev, cur);
        prev = cur;
    }
    sum += ltcIntegrateEdge(prev, first);
    return abs(sum);  // facing is decided by the caller (one-sided lights)
}

// Form factor of quad `c` (world corners) seen from P with normal N, view V, through the inverse LTC matrix Minv.
float ltcEvaluate(vec3 N, vec3 V, vec3 P, mat3 Minv, vec3 c0, vec3 c1, vec3 c2, vec3 c3) {
    vec3 T1 = normalize(V - N * dot(V, N));
    vec3 T2 = cross(N, T1);
    mat3 M = Minv * transpose(mat3(T1, T2, N));
    return ltcPolygon(M * (c0 - P), M * (c1 - P), M * (c2 - P), M * (c3 - P));
}

// Inverse LTC matrix for GGX at this roughness / view angle (table: x = roughness, y = sqrt(1 - N.V)).
mat3 ltcMatrix(sampler2D lut, float roughness, float NoV) {
    vec2 uv = vec2(clamp(roughness, 0.0, 1.0), sqrt(max(1.0 - clamp(NoV, 0.0, 1.0), 0.0)));
    uv = uv * (63.0 / 64.0) + 0.5 / 64.0;
    vec4 t = textureLod(lut, uv, 0.0);
    return mat3(vec3(t.x, 0.0, t.y), vec3(0.0, 1.0, 0.0), vec3(t.z, 0.0, t.w));
}

#endif
