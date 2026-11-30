#pragma once
// Training profiles on disk: profiles/*.json in the project (BRT_PROFILES=<folder> elsewhere, for tests), one per
// robot file, found by the "robot" path they name (relative to the project when inside it). The format is the one
// tools/train/robot_profile.py reads; RobotProfile (physics.h) is the profile in memory.
#include "physics.h"

#include <string>

namespace profiles {

std::string folder();
// A robot file's identity: its path relative to the project when inside it, forward slashes, lower case.
std::string robotKey(const std::string& robotPath);
// The profile file of a robot file ("" if it has none).
std::string fileFor(const std::string& robotPath);
// Reads a robot's profile (false: none, or err says what is wrong with it). file: where it was.
bool load(const std::string& robotPath, RobotProfile& p, std::string& file, std::string& err);
// Writes it (to its existing file, else profiles/<folder>_<file name>.json); file: where.
bool save(const std::string& robotPath, const RobotProfile& p, std::string& file, std::string& err);

}  // namespace profiles
