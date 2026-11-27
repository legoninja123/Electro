#version 460
#extension GL_GOOGLE_include_directive : require
#include "post.glsl"

// Final image: bloom (+ lens dirt) -> exposure (manual or eye adaptation) -> white balance and grading
// -> view transform (AgX + looks / Filmic / Standard / Khronos PBR Neutral) -> lift/gamma/gain
// -> vignette, chromatic aberration, grain -> halo-free sharpening -> sRGB + dither.
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2D uInput;
layout(set = 0, binding = 1) uniform sampler2D uBloom;
layout(push_constant, scalar) uniform Push { PostRef post; ExposureRef exposure; } pcs;

#define VT_AGX 0u
#define VT_FILMIC 1u
#define VT_STANDARD 2u
#define VT_NEUTRAL 3u

// ---- AgX (Benjamin Wrensch's fit of Troy Sobotka's AgX, as used by Blender)
vec3 agxContrast(vec3 x) {
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}
vec3 agxEncode(vec3 v) {
    const mat3 m = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                        0.0784335999999992, 0.878468636469772, 0.0784336,
                        0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const float minEv = -12.47393, maxEv = 4.026069;
    v = m * v;
    v = clamp(log2(max(v, vec3(1e-10))), minEv, maxEv);
    return agxContrast((v - minEv) / (maxEv - minEv));
}
vec3 agxDecode(vec3 v) {
    const mat3 mi = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                         -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                         -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    return pow(max(mi * v, vec3(0.0)), vec3(2.2));
}
// Blender's AgX looks, approximated with slope / power / saturation on the encoded image.
vec3 agxLook(vec3 v, uint look) {
    vec3 slope = vec3(1.0), power = vec3(1.0);
    float sat = 1.0, pivot = 0.0;
    if (look == 1u) { power = vec3(1.35); sat = 1.4; }                                   // Punchy
    else if (look == 2u) { slope = vec3(1.0, 0.9, 0.5); power = vec3(0.8); sat = 1.3; }  // Golden
    else if (look == 3u) { sat = 0.0; }                                                  // Greyscale
    else if (look >= 4u && look <= 9u) {                                                 // contrast family
        const float k[6] = float[](1.6, 1.35, 1.15, 0.9, 0.8, 0.65);
        power = vec3(k[look - 4u]);
        pivot = 0.6;  // ~ mid grey in AgX log encoding
    }
    if (pivot > 0.0) v = pivot * pow(max(v / pivot, vec3(0.0)), power);
    else v = pow(max(v * slope, vec3(0.0)), power);
    float l = postLuma(v);
    return l + sat * (v - l);
}
// Filmic (Blender 2.8 - 3.x) approximation: log encoding over -10..+6.5 stops + S-curve.
vec3 filmic(vec3 c) {
    vec3 l = clamp((log2(max(c, vec3(1e-10)) / 0.18) + 10.0) / 16.5, 0.0, 1.0);
    vec3 s = agxContrast(l * 0.92 + 0.04);
    return pow(max(s, vec3(0.0)), vec3(2.2));
}
// Khronos PBR Neutral tone mapper (exact).
vec3 pbrNeutral(vec3 color) {
    const float startCompression = 0.8 - 0.04, desaturation = 0.15;
    float x = min(color.r, min(color.g, color.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;
    float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) return color;
    const float d = 1.0 - startCompression;
    float newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;
    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return mix(color, vec3(newPeak), g);
}

vec3 linearToSrgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}
float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
// Static procedural lens dirt: 48 soft, overlapping round smudges (no grid, so no hard edges),
// a little stronger towards the edges of the frame like a real dirty lens.
float lensDirt(vec2 uv) {
    float d = 0.0;
    for (int i = 0; i < 48; i++) {
        vec2 c = vec2(hash12(vec2(float(i), 1.7)), hash12(vec2(float(i), 9.1)));
        float r = mix(0.03, 0.16, hash12(vec2(float(i), 4.3)));
        float k = mix(0.3, 1.0, hash12(vec2(float(i), 7.9)));
        vec2 dv = (uv - c) * vec2(1.7, 1.0);
        d += k * exp(-dot(dv, dv) / (r * r));
    }
    return d * (0.5 + 0.8 * length(uv - 0.5));
}

vec3 hdrAt(ivec2 p, ivec2 size, vec2 uv, PostData pd) {
    p = clamp(p, ivec2(0), size - 1);
    if (pd.chromatic > 0.0) {
        vec2 dir = (uv - 0.5) * pd.chromatic * 0.012;
        return vec3(textureLod(uInput, uv + dir, 0.0).r, texelFetch(uInput, p, 0).g, textureLod(uInput, uv - dir, 0.0).b);
    }
    return texelFetch(uInput, p, 0).rgb;
}

vec3 display(vec3 c, vec2 uv, PostData pd, float exposure) {
    if (pd.raw != 0u) return c;
    vec3 bloom = textureLod(uBloom, uv, 0.0).rgb * pd.bloomTint;
    c = mix(c, bloom, pd.bloomIntensity) + bloom * (pd.lensDirt * lensDirt(uv) * 0.25);
    c *= exposure;
    // White balance (LMS), contrast around mid grey, saturation.
    const mat3 toLMS = mat3(0.390405, 0.0708416, 0.0231082, 0.549941, 0.963172, 0.128021, 0.00892632, 0.00135775, 0.936245);
    const mat3 fromLMS = mat3(2.85847, -0.210182, -0.041812, -1.62879, 1.15820, -0.118169, -0.024891, 0.000324281, 1.06867);
    c = fromLMS * ((toLMS * c) * pd.wbCoeffs);
    c = 0.18 * pow(max(c / 0.18, vec3(0.0)), vec3(pd.contrast));
    float l = postLuma(c);
    c = max(vec3(l) + (c - l) * pd.saturation, vec3(0.0));
    // View transform
    if (pd.viewTransform == VT_FILMIC) c = filmic(c);
    else if (pd.viewTransform == VT_STANDARD) c = clamp(c, 0.0, 1.0);
    else if (pd.viewTransform == VT_NEUTRAL) c = clamp(pbrNeutral(c), 0.0, 1.0);
    else c = agxDecode(agxLook(agxEncode(c), pd.look));
    // Lift / gamma / gain (display space, ASC-CDL style), rgb * master.
    vec3 lift = pd.lift.rgb * pd.lift.w, gain = pd.gain.rgb * pd.gain.w, gam = max(pd.gammaG.rgb * pd.gammaG.w, vec3(0.05));
    c = gain * (c + lift * (1.0 - c));
    c = pow(max(c, vec3(0.0)), 1.0 / gam);
    return c;
}

void main() {
    PostData pd = pcs.post.p;
    ivec2 size = textureSize(uInput, 0);
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec2 uv = (vec2(p) + 0.5) / vec2(size);
    float exposure = pd.exposureMul;
    if (pd.autoExposure != 0u) exposure = exp2(pcs.exposure.s.ev + pd.exposureComp);
    vec3 h = hdrAt(p, size, uv, pd);
    if (pd.sharpen > 0.0 && pd.raw == 0u) {
        // Sharpen in linear HDR (cheap: one tone map per pixel), clamped to the neighbourhood: no halos.
        vec3 n = texelFetch(uInput, clamp(p + ivec2(0, -1), ivec2(0), size - 1), 0).rgb;
        vec3 s = texelFetch(uInput, clamp(p + ivec2(0, 1), ivec2(0), size - 1), 0).rgb;
        vec3 e = texelFetch(uInput, clamp(p + ivec2(1, 0), ivec2(0), size - 1), 0).rgb;
        vec3 w = texelFetch(uInput, clamp(p + ivec2(-1, 0), ivec2(0), size - 1), 0).rgb;
        vec3 mn = min(h, min(min(n, s), min(e, w))), mx = max(h, max(max(n, s), max(e, w)));
        h = clamp(h + (4.0 * h - (n + s + e + w)) * (pd.sharpen * 0.25), mn, mx);
    }
    vec3 c = display(h, uv, pd, exposure);
    if (pd.raw == 0u) {
        vec2 d = (uv - 0.5) * vec2(float(size.x) / float(size.y), 1.0);
        c *= mix(1.0, smoothstep(1.25, 0.25, length(d)), pd.vignette);
        if (pd.grain > 0.0) {
            float g = hash12(vec2(p) + float(pd.frameIndex % 64u) * 17.13) - 0.5;
            c += c * g * pd.grain * 0.35 + g * pd.grain * 0.01;
        }
    }
    float noise = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    outColor = vec4(linearToSrgb(c) + (noise - 0.5) / 255.0, 1.0);
}
