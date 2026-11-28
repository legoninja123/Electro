// Shared by lighting.comp and gi_diffuse.comp (needs PI, uEnvSpec, uRadiance, uVoxNormal and the VOX_* macros).
float voxelSizeW() { return pcs.frame.f.voxLevel[0].w / pcs.frame.f.voxelRes; }

// Hemisphere irradiance (E/pi) from 6 cones; sky fills whatever the voxels don't occlude.
vec3 diffuseGI(vec3 P, vec3 N) {
    vec3 up = abs(N.z) < 0.999 ? vec3(0, 0, 1) : vec3(1, 0, 0);
    vec3 T = normalize(cross(up, N)), B = cross(N, T);
    // Start a little further out where the surface lies in a coarser level (its voxels are bigger).
    int k = max(voxLevelAt(P, 0.0, 0), 0);
    float vs = voxelSizeW() * exp2(float(k));
    vec3 origin = P + N * vs;
    float maxDist = VOX_LV(VOX_COUNT - 1).w * 0.25;
    float skyMip = pcs.frame.f.envMips - 1.0;
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 6; i++) {
        vec3 d;
        float w;
        if (i == 0) { d = N; w = 0.25; }
        else {
            float phi = float(i - 1) * (2.0 * PI / 5.0);
            d = normalize(N * 0.5 + (T * cos(phi) + B * sin(phi)) * 0.866);
            w = 0.15;
        }
        vec4 c = voxConeTrace(uRadiance, uVoxNormal, origin, P, N, d, 0.577, vs, maxDist, 16, 0.75, 0.0, true);
        vec3 sky = textureLod(uEnvSpec, d, skyMip).rgb * pcs.frame.f.iblIntensity;
        sum += w * (c.rgb * pcs.frame.f.giIntensity + (1.0 - c.a) * sky);
    }
    return sum;
}
