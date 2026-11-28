#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

// Glass thickness pass: the nearest back face of transparent objects (depth attachment) and its outward
// normal. The glass shader marches the refracted ray inside the object until it crosses this surface,
// then refracts it a second time on the way out (a solid glass ball shows the world upside down).
layout(location = 1) in vec3 vNormal;
layout(location = 0) out vec4 outNormal;

void main() {
    float l = length(vNormal);
    outNormal = vec4(l > 1e-8 ? vNormal / l : vec3(0.0, 0.0, 1.0), 1.0);
}
