#pragma once
#include <string>
#include <vector>

struct App;

// One entry per user-facing setting: drives --set name=value, settings persistence and presets.
struct SettingRef {
    const char* key;
    enum Type { Float, Bool, UInt, Vec3, Vec4 } type;
    void* ptr;
};

std::vector<SettingRef> settingRegistry(App& app);
bool applySetting(App& app, const std::string& key, const std::string& value);
void saveSettings(App& app, const std::string& path);
void loadSettings(App& app, const std::string& path);
void resetSettings(App& app);

enum QualityPreset { PRESET_LOW = 0, PRESET_MEDIUM = 1, PRESET_HIGH = 2, PRESET_EPIC = 3 };
void applyQualityPreset(App& app, int preset);
struct RenderSettings;
// "Ultra performance": the user's settings with every expensive effect off (they are not modified).
RenderSettings performanceSettings(const RenderSettings& in);
