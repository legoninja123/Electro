#ifndef POST_GLSL
#define POST_GLSL
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// Per-frame post-processing parameters (mirrors GpuPostData in renderer.h).
struct PostData {
    float exposureMul; uint autoExposure; float exposureComp; float sharpen;
    float bloomIntensity; float lensDirt; uint viewTransform; uint look;
    vec3 bloomTint; float contrast;
    float saturation; float vignette; float chromatic; float grain;
    vec3 wbCoeffs; uint frameIndex;
    vec4 lift; vec4 gammaG; vec4 gain;     // rgb + master
    float aeMinEV; float aeMaxEV; float aeSpeedUp; float aeSpeedDown;
    float aeLowPct; float aeHighPct; float dt; uint raw;
    // depth of field (lengths in meters, sensor in mm)
    float focusDistance; float fstop; float focalLength; float sensorWidth;
    float maxCoc; uint dof; uint autoFocus; float znear;
    // motion blur
    float shutter; uint motionBlur; vec2 resolution;
};
struct ExposureState { float ev; float avgLum; uint initialized; float pad; };

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer PostRef { PostData p; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer ExposureRef { ExposureState s; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer HistogramRef { uint bins[256]; };

const float kHistMinLog = -14.0, kHistMaxLog = 10.0;  // log2 luminance range of the histogram

float postLuma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// Signed circle of confusion in full-resolution pixels (negative = in front of the focus plane).
float circleOfConfusion(float viewDepth, PostData p) {
    float f = p.focalLength;                         // meters
    float A = f / max(p.fstop, 0.1);                 // aperture diameter
    float D = max(viewDepth, 1e-3), Df = max(p.focusDistance, f * 1.01);
    float cocSensor = A * f * (D - Df) / (D * (Df - f));               // meters on the sensor
    float px = cocSensor * 1000.0 / p.sensorWidth * p.resolution.x * 0.5;  // radius in pixels
    return clamp(px, -p.maxCoc, p.maxCoc);
}
#endif
