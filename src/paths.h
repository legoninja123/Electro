#pragma once
#include <string>

// Where Electro finds its files. Everything is relative to the app folder, so Electro runs from anywhere:
//   - packaged (tools/package.ps1): the folder with Electro.exe, which holds shaders/, assets/, tools/, tasks/,
//     third_party/ (MuJoCo's examples, the Menagerie robots), docs/ and python/ (a portable Python for training);
//   - developer build: the project folder (build/Electro.exe -> its parent), with the project's .venv.
// The app folder is the first of: the exe's folder, its parent, that holds tools/train/train.py.
namespace paths {
std::string appRoot();       // no trailing slash
std::string exeDir();        // the folder of Electro.exe
std::string mujocoModels();  // MuJoCo's bundled example models
std::string python();        // python.exe for the tools: <root>/python (packaged) or <root>/.venv (developer); "" if none
bool portable();             // running from a packaged app folder
}  // namespace paths
