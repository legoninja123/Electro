#ifndef SKY_GLSL
#define SKY_GLSL
// Physically based single-scattering atmosphere (Rayleigh + Mie), Nishita-style ray march.
// Z is up (Blender convention). Only evaluated when the sky changes, baked into a cubemap.

const float SKY_PI = 3.14159265359;

vec2 raySphere(vec3 r0, vec3 rd, float sr) {
    float b = 2.0 * dot(rd, r0);
    float c = dot(r0, r0) - sr * sr;
    float d = b * b - 4.0 * c;
    if (d < 0.0) return vec2(1e5, -1e5);
    float s = sqrt(d);
    return vec2((-b - s) * 0.5, (-b + s) * 0.5);
}

vec3 atmosphere(vec3 dir, vec3 toSun, float sunIntensity) {
    const float rPlanet = 6371e3, rAtmos = 6471e3;
    const vec3 kRlh = vec3(5.5e-6, 13.0e-6, 22.4e-6);
    const float kMie = 9e-6, shRlh = 8e3, shMie = 1.2e3, g = 0.76;
    const int iSteps = 24, jSteps = 8;
    vec3 r0 = vec3(0.0, 0.0, rPlanet + 2.0);

    vec2 p = raySphere(r0, dir, rAtmos);
    if (p.x > p.y) return vec3(0.0);
    p.x = max(p.x, 0.0);
    vec2 pl = raySphere(r0, dir, rPlanet);
    if (pl.x > 0.0) p.y = min(p.y, pl.x);
    float iStep = (p.y - p.x) / float(iSteps);
    float mu = dot(dir, toSun), mumu = mu * mu, gg = g * g;
    float pRlh = 3.0 / (16.0 * SKY_PI) * (1.0 + mumu);
    float pMie = 3.0 / (8.0 * SKY_PI) * ((1.0 - gg) * (mumu + 1.0)) / (pow(1.0 + gg - 2.0 * mu * g, 1.5) * (2.0 + gg));

    vec3 totalRlh = vec3(0.0), totalMie = vec3(0.0);
    float iOdRlh = 0.0, iOdMie = 0.0, iTime = p.x;
    for (int i = 0; i < iSteps; i++) {
        vec3 iPos = r0 + dir * (iTime + iStep * 0.5);
        float iHeight = length(iPos) - rPlanet;
        float odRlh = exp(-iHeight / shRlh) * iStep;
        float odMie = exp(-iHeight / shMie) * iStep;
        iOdRlh += odRlh;
        iOdMie += odMie;
        float jStep = raySphere(iPos, toSun, rAtmos).y / float(jSteps);
        float jOdRlh = 0.0, jOdMie = 0.0, jTime = 0.0;
        for (int j = 0; j < jSteps; j++) {
            vec3 jPos = iPos + toSun * (jTime + jStep * 0.5);
            float jHeight = length(jPos) - rPlanet;
            jOdRlh += exp(-jHeight / shRlh) * jStep;
            jOdMie += exp(-jHeight / shMie) * jStep;
            jTime += jStep;
        }
        vec3 attn = exp(-(kMie * (iOdMie + jOdMie) + kRlh * (iOdRlh + jOdRlh)));
        totalRlh += odRlh * attn;
        totalMie += odMie * attn;
        iTime += iStep;
    }
    return sunIntensity * (pRlh * kRlh * totalRlh + pMie * kMie * totalMie);
}

// Sky + simple ground (below the horizon) radiance for a world direction.
vec3 skyRadiance(vec3 dir, vec3 sunDir, float sunIntensity, vec3 sunColor) {
    vec3 toSun = -sunDir;
    float sunScale = sunIntensity * 2.6;
    if (dir.z >= 0.0) return atmosphere(dir, toSun, sunScale) * sunColor;
    // Ground: lambertian, lit by sun + sky, blended into the horizon haze.
    vec3 horizon = atmosphere(normalize(vec3(dir.xy, 0.0) + vec3(0.0, 0.0, 0.002)), toSun, sunScale) * sunColor;
    vec3 ground = vec3(0.22, 0.21, 0.2) / SKY_PI * sunColor * sunIntensity * (max(toSun.z, 0.0) + 0.15);
    return mix(horizon, ground, smoothstep(0.0, 0.08, -dir.z));
}

// Cubemap texel -> direction (standard Vulkan/GL face convention).
vec3 cubeDir(uint face, vec2 uv) {
    vec2 c = uv * 2.0 - 1.0;
    vec3 d;
    if (face == 0u) d = vec3(1.0, -c.y, -c.x);
    else if (face == 1u) d = vec3(-1.0, -c.y, c.x);
    else if (face == 2u) d = vec3(c.x, 1.0, c.y);
    else if (face == 3u) d = vec3(c.x, -1.0, -c.y);
    else if (face == 4u) d = vec3(c.x, -c.y, 1.0);
    else d = vec3(-c.x, -c.y, -1.0);
    return normalize(d);
}
#endif
