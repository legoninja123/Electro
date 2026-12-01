#include "settings.h"

#include "app.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

std::vector<SettingRef> settingRegistry(App& a) {
    RenderSettings& r = a.settings;
    using T = SettingRef;
    return {
        // keys kept stable: they are also used by --set and in saved settings files
        {"exposure", T::Float, &r.exposure}, {"sharpen", T::Float, &r.sharpen}, {"taa", T::Bool, &r.taa}, {"upscale", T::UInt, &r.upscaleMode},
        {"bloom", T::Bool, &r.bloom}, {"bloomintensity", T::Float, &r.bloomIntensity}, {"bloomtint", T::Vec3, &r.bloomTint},
        {"lensdirt", T::Float, &r.lensDirt},
        {"ao", T::Bool, &r.ao}, {"aoradius", T::Float, &r.aoRadius}, {"aostrength", T::Float, &r.aoStrength},
        {"shadows", T::Bool, &r.shadows}, {"shadowres", T::UInt, &r.shadowResolution},
        {"shadowdistance", T::Float, &r.shadowDistance}, {"shadowsoftness", T::Float, &r.shadowSoftness},
        {"shadowbias", T::Float, &r.shadowBias}, {"slopebias", T::Float, &r.shadowSlopeBias},
        {"cascadesplit", T::Float, &r.cascadeLambda}, {"shadowcache", T::Bool, &r.shadowCache},
        {"localshadows", T::Bool, &r.localShadows}, {"softshadows", T::Bool, &r.softShadows}, {"contactshadows", T::Bool, &r.contactShadows}, {"emitterlights", T::Bool, &r.emitterLights},
        {"sky", T::Float, &r.skyIntensity}, {"proceduralsky", T::Bool, &r.proceduralSky}, {"ibl", T::Float, &r.iblIntensity},
        {"overrideworld", T::Bool, &r.overrideBlenderWorld},
        {"lod", T::Bool, &r.lod}, {"lodpx", T::Float, &r.lodPixels}, {"occlusion", T::Bool, &r.occlusionCulling},
        {"gi", T::Bool, &r.gi}, {"gispec", T::Bool, &r.giSpecular}, {"ssr", T::Bool, &r.ssr},
        {"giint", T::Float, &r.giIntensity}, {"gicoverage", T::Float, &r.giRange}, {"gibounce", T::Bool, &r.giMultiBounce}, {"screengi", T::Bool, &r.screenGI}, {"reflmaxrough", T::Float, &r.ssrMaxRoughness},
        {"fog", T::Bool, &r.fog}, {"fogdensity", T::Float, &r.fogDensityScale}, {"fogdistance", T::Float, &r.fogDistance},
        {"manualfog", T::Bool, &r.manualFog}, {"manualfogdensity", T::Float, &r.manualFogDensity},
        {"manualfogcolor", T::Vec3, &r.manualFogColor},
        {"autoexposure", T::Bool, &r.autoExposure}, {"exposurecomp", T::Float, &r.exposureCompensation},
        {"aemin", T::Float, &r.aeMinEV}, {"aemax", T::Float, &r.aeMaxEV}, {"aespeedup", T::Float, &r.aeSpeedUp},
        {"aespeeddown", T::Float, &r.aeSpeedDown},
        {"viewtransform", T::UInt, &r.viewTransform}, {"look", T::UInt, &r.look}, {"blendercolor", T::Bool, &r.useBlenderColor},
        {"contrast", T::Float, &r.contrast}, {"saturation", T::Float, &r.saturation},
        {"temperature", T::Float, &r.temperature}, {"tint", T::Float, &r.tint},
        {"lift", T::Vec4, &r.lift}, {"gamma", T::Vec4, &r.gammaGrade}, {"gain", T::Vec4, &r.gain},
        {"vignette", T::Float, &r.vignette}, {"chromatic", T::Float, &r.chromaticAberration}, {"grain", T::Float, &r.filmGrain},
        {"dof", T::Bool, &r.dof}, {"dofblender", T::Bool, &r.dofFromBlender}, {"dofautofocus", T::Bool, &r.dofAutoFocus},
        {"focus", T::Float, &r.dofFocusDistance}, {"fstop", T::Float, &r.dofFStop}, {"dofradius", T::Float, &r.dofMaxRadius},
        {"motionblur", T::Bool, &r.motionBlur}, {"shutter", T::Float, &r.motionBlurShutter},
        {"sun", T::Float, &a.sunStrength}, {"elevation", T::Float, &a.sunElevation}, {"azimuth", T::Float, &a.sunAzimuth},
        {"suncolor", T::Vec3, &a.sunColor}, {"sunangle", T::Float, &a.sunAngleDeg},
    };
}

bool applySetting(App& app, const std::string& key, const std::string& value) {
    for (const SettingRef& s : settingRegistry(app)) {
        if (key != s.key) continue;
        float v[4] = {0, 0, 0, 0};
        int n = sscanf(value.c_str(), "%f,%f,%f,%f", &v[0], &v[1], &v[2], &v[3]);
        if (n <= 0) return false;
        switch (s.type) {
            case SettingRef::Float: *(float*)s.ptr = v[0]; break;
            case SettingRef::Bool: *(bool*)s.ptr = v[0] != 0.0f; break;
            case SettingRef::UInt: *(uint32_t*)s.ptr = (uint32_t)v[0]; break;
            case SettingRef::Vec3: for (int i = 0; i < 3; i++) ((float*)s.ptr)[i] = n == 1 ? v[0] : v[i]; break;
            case SettingRef::Vec4: for (int i = 0; i < 4; i++) ((float*)s.ptr)[i] = n == 1 ? v[0] : v[i]; break;
        }
        return true;
    }
    return false;
}

static std::string g_userDir;  // (setUserDir: automated runs get their own folder)

void setUserDir(const std::string& dir) { g_userDir = dir; }

std::string userFile(const char* name) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const char* appdata = std::getenv("APPDATA");
    const char* over = std::getenv("BRT_USER_DIR");
    fs::path dir = over && over[0]      ? fs::path(over)
                   : !g_userDir.empty() ? fs::path(g_userDir)
                   : appdata && appdata[0] ? fs::path(appdata) / "Electro"
                                           : fs::path(".");
    fs::create_directories(dir, ec);
    fs::path p = dir / name;
    fs::path old = fs::path("blender_rt_" + std::string(name));  // (older builds: the working folder)
    if (!fs::exists(p, ec) && fs::exists(old, ec)) fs::copy_file(old, p, ec);
    return p.string();
}

std::string screenshotFolder(const App& app) {
    namespace fs = std::filesystem;
    if (!app.screenshotDir.empty()) return app.screenshotDir;
    const char* home = std::getenv("USERPROFILE");
    fs::path p = home && home[0] ? fs::path(home) / "Pictures" / "Electro" : fs::absolute("screenshots");
    return p.string();
}

std::string formatSetting(const SettingRef& s) {
    char buf[128];
    const float* p = (const float*)s.ptr;
    switch (s.type) {
        case SettingRef::Float: snprintf(buf, sizeof(buf), "%.9g", *p); break;
        case SettingRef::Bool: snprintf(buf, sizeof(buf), "%d", *(const bool*)s.ptr ? 1 : 0); break;
        case SettingRef::UInt: snprintf(buf, sizeof(buf), "%u", *(const uint32_t*)s.ptr); break;
        case SettingRef::Vec3: snprintf(buf, sizeof(buf), "%.9g,%.9g,%.9g", p[0], p[1], p[2]); break;
        case SettingRef::Vec4: snprintf(buf, sizeof(buf), "%.9g,%.9g,%.9g,%.9g", p[0], p[1], p[2], p[3]); break;
        default: buf[0] = 0;
    }
    return buf;
}

void saveSettings(App& app, const std::string& path) {
    std::ofstream f(path);
    f << "# Electro settings (key = value)\n";
    for (const SettingRef& s : settingRegistry(app)) f << s.key << " = " << formatSetting(s) << "\n";
}

void loadSettings(App& app, const std::string& path) {
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        auto trim = [](std::string t) {
            size_t a = t.find_first_not_of(" \t\r"), b = t.find_last_not_of(" \t\r");
            return a == std::string::npos ? std::string() : t.substr(a, b - a + 1);
        };
        applySetting(app, trim(line.substr(0, eq)), trim(line.substr(eq + 1)));
    }
}

void resetSettings(App& app) {
    app.settings = RenderSettings{};
    App defaults;
    app.sunAzimuth = defaults.sunAzimuth;
    app.sunElevation = defaults.sunElevation;
    app.sunStrength = defaults.sunStrength;
    app.sunColor = defaults.sunColor;
}

void applyQualityPreset(App& app, int preset) {
    RenderSettings& r = app.settings;
    switch (preset) {
        case PRESET_LOW:
            r.upscaleMode = 3;
            r.shadowResolution = 1024; r.shadowDistance = 60.0f; r.lodPixels = 2.0f; r.ao = false;
            r.gi = false; r.giSpecular = false; r.ssr = false; r.giMultiBounce = false; r.fog = true; r.bloom = true; r.localShadows = false;
            break;
        case PRESET_MEDIUM:
            r.upscaleMode = 1;
            r.shadowResolution = 2048; r.shadowDistance = 90.0f; r.lodPixels = 1.5f; r.ao = true;
            r.gi = true; r.giSpecular = false; r.ssr = true; r.giMultiBounce = true; r.fog = true; r.bloom = true; r.localShadows = true;
            break;
        case PRESET_HIGH:
            r.upscaleMode = 0;
            r.shadowResolution = 2048; r.shadowDistance = 120.0f; r.lodPixels = 1.0f; r.ao = true;
            r.gi = true; r.giSpecular = true; r.ssr = true; r.giMultiBounce = true; r.fog = true; r.bloom = true; r.localShadows = true;
            break;
        case PRESET_EPIC:
            r.upscaleMode = 0;
            r.shadowResolution = 4096; r.shadowDistance = 200.0f; r.lodPixels = 0.75f; r.ao = true;
            r.gi = true; r.giSpecular = true; r.ssr = true; r.giMultiBounce = true; r.fog = true; r.bloom = true; r.localShadows = true;
            break;
        default: break;
    }
}

RenderSettings performanceSettings(const RenderSettings& in) {
    RenderSettings r = in;
    if (r.taa) r.upscaleMode = std::max(r.upscaleMode, 3u);  // half resolution, rebuilt by TAA
    r.gi = r.giSpecular = r.ssr = r.screenGI = r.giMultiBounce = false;
    r.ao = false;
    r.fog = false;
    r.softShadows = r.contactShadows = r.localShadows = false;
    r.shadowResolution = 1024;
    r.shadowDistance = std::min(r.shadowDistance, 60.0f);
    r.shadowCache = true;
    r.lodPixels = std::max(r.lodPixels, 2.0f);
    r.dof = r.motionBlur = false;
    r.bloom = false;
    return r;
}
