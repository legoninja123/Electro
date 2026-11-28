#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "common.glsl"

// Shadow casters that are not fully opaque:
//  - alpha clip: cut out by the texture alpha (leaves, fences)
//  - glass / alpha blend: partial shadow. A fixed dither pattern in shadow-map texels keeps a fraction of
//    the texels (the opacity); the soft shadow filter turns it into a smooth half-shadow. The pattern is
//    tied to the (snapped) shadow map, so it does not crawl or flicker.
layout(location = 0) flat in uint vInstance;
layout(location = 1) in vec2 vUV;
layout(set = 1, binding = 0) uniform sampler2D uTextures[];

void main() {
    Instance inst = pc.instances.i[vInstance];
    float alpha = inst.baseColor.a;
    if ((inst.flags & INST_ALPHA_TEX) != 0u && inst.texBase >= 0) alpha *= texture(uTextures[nonuniformEXT(inst.texBase)], materialUV(inst, vUV)).a;
    if (inst.alphaCutoff > 0.0) {
        if (alpha < inst.alphaCutoff) discard;
        return;
    }
    // Clear glass lets most light through (caustics spread it around): roughly half a shadow.
    float opacity = alpha * (1.0 - 0.55 * clamp(inst.transmission, 0.0, 1.0));
    float h = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    if (h >= opacity) discard;
}
