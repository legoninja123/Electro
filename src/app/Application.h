#pragma once

#include <string>

#include "app/AppState.h"

struct GLFWwindow;

namespace electro {

class Application {
public:
    Application();
    ~Application();
    Application(const Application&) = delete;
    Application& operator=(const Application&) = delete;

    /// Creates the window, runs the UI loop and returns the process exit code.
    int run();

private:
    bool initialize();
    void shutdown();
    void frame();
    void drawMenuBar();
    void drawToolbar();
    void drawStatusBar();
    void drawDockSpace();
    void drawFileDialog();

    GLFWwindow* window_ = nullptr;
    AppState state_;
    std::string iniPath_;
    std::string nodeEditorSettingsPath_;
    bool showFileDialog_ = false;
    bool fileDialogIsSave_ = false;
    std::string fileDialogPath_;
    bool layoutInitialized_ = false;
};

}  // namespace electro
