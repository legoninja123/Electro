#pragma once
// Servo presets: how real hobby / smart servos behave (sim-to-real). Built-ins come from typical datasheet values;
// the user's own presets live in %APPDATA%\Electro\servo_presets.txt and can be added, edited and deleted.
#include "physics.h"

#include <string>
#include <vector>

namespace servolib {

std::vector<ServoPreset> builtins();
// All presets: built-ins first, then the user's (loaded once from the library file).
const std::vector<ServoPreset>& all();
std::vector<ServoPreset>& user();  // the user's presets (edit, then save())
bool save();                       // writes the user's presets
void setReadOnly(bool ro);         // tests: keep edits in memory only
std::string libraryPath();
const ServoPreset* find(const std::string& name);
std::string uniqueName(const std::string& base);
void rebuild();  // after editing user(): refresh all()

// Hobby-servo units <-> SI
inline float kgcmToNm(float kgcm) { return kgcm * 0.0980665f; }
inline float nmToKgcm(float nm) { return nm / 0.0980665f; }
inline float secPer60ToRadS(float s) { return s > 0.0f ? 1.0471976f / s : 0.0f; }
inline float radSToSecPer60(float w) { return w > 0.0f ? 1.0471976f / w : 0.0f; }

}  // namespace servolib
