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
std::string formatSetting(const SettingRef& s);  // the value as saved ("0.5", "1", "1,0.9,0.8")
void loadSettings(App& app, const std::string& path);
void resetSettings(App& app);
// Where Electro keeps a per-user file (settings.ini, ui.ini, physics.txt, hardware.json): %APPDATA%\Electro\<name>.
// The first time, a file left by older builds in the working folder (blender_rt_<name>) is copied there.
std::string userFile(const char* name);
// Where userFile() keeps things instead of %APPDATA%\Electro (BRT_USER_DIR wins over it). Automated runs (captures,
// tests, unattended training) use a fresh temporary folder: they never read or change the user's last session.
void setUserDir(const std::string& dir);
// Where F12 screenshots go: Preferences > File Paths, else <Pictures>\Electro (created on demand).
std::string screenshotFolder(const App& app);

enum QualityPreset { PRESET_LOW = 0, PRESET_MEDIUM = 1, PRESET_HIGH = 2, PRESET_EPIC = 3 };
void applyQualityPreset(App& app, int preset);
struct RenderSettings;
// "Ultra performance": the user's settings with every expensive effect off (they are not modified).
RenderSettings performanceSettings(const RenderSettings& in);
