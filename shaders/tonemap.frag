#version 460
// Bloom composite + exposure + AgX view transform (Blender's default) + light,
// halo-free sharpening + sRGB encode (swapchain is UNORM so the UI blends correctly).
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2D uInput;
layout(set = 0, binding = 1) uniform sampler2D uBloom;
layout(push_constant) uniform Push {
    float exposure;
    float sharpen;
    float bloomIntensity;
    uint raw;
} pcs;

vec3 agxContrast(vec3 x) {
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}
vec3 agx(vec3 v) {
    const mat3 m = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                        0.0784335999999992, 0.878468636469772, 0.0784336,
                        0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const float minEv = -12.47393, maxEv = 4.026069;
    v = m * v;
    v = clamp(log2(max(v, vec3(1e-10))), minEv, maxEv);
    v = (v - minEv) / (maxEv - minEv);
    return agxContrast(v);
}
vec3 agxEotf(vec3 v) {
    const mat3 mi = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                         -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                         -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    v = mi * v;
    return pow(max(v, vec3(0.0)), vec3(2.2));
}
vec3 linearToSrgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}

vec3 display(ivec2 p, ivec2 size) {
    p = clamp(p, ivec2(0), size - 1);
    vec3 c = texelFetch(uInput, p, 0).rgb;
    if (pcs.raw != 0u) return c;
    vec3 bloom = textureLod(uBloom, (vec2(p) + 0.5) / vec2(size), 0.0).rgb;
    c = mix(c, bloom, pcs.bloomIntensity);
    return agxEotf(agx(c * pcs.exposure));
}

void main() {
    ivec2 size = textureSize(uInput, 0);
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 c = display(p, size);
    if (pcs.sharpen > 0.0 && pcs.raw == 0u) {
        vec3 n = display(p + ivec2(0, -1), size), s = display(p + ivec2(0, 1), size);
        vec3 e = display(p + ivec2(1, 0), size), w = display(p + ivec2(-1, 0), size);
        vec3 mn = min(c, min(min(n, s), min(e, w)));
        vec3 mx = max(c, max(max(n, s), max(e, w)));
        c = clamp(c + (4.0 * c - (n + s + e + w)) * (pcs.sharpen * 0.25), mn, mx);
    }
    // Tiny dither breaks up 8-bit banding in smooth sky gradients.
    float noise = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    outColor = vec4(linearToSrgb(c) + (noise - 0.5) / 255.0, 1.0);
}
