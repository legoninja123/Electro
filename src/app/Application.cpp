#include "app/Application.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <imgui_internal.h>
#include <imgui_node_editor.h>
#include <imgui_stdlib.h>

#include <GLFW/glfw3.h>

#include "core/Boards.h"
#include "ui/Panels.h"

namespace ed = ax::NodeEditor;
namespace fs = std::filesystem;

namespace electro {
namespace {

fs::path configDirectory() {
#ifdef _WIN32
    const char* appData = std::getenv("APPDATA");
    fs::path root = appData ? fs::path(appData) : fs::current_path();
#else
    const char* home = std::getenv("HOME");
    fs::path root = home ? fs::path(home) / ".config" : fs::current_path();
#endif
    fs::path directory = root / "Electro";
    std::error_code ec;
    fs::create_directories(directory, ec);
    return directory;
}

void glfwErrorCallback(int error, const char* description) {
    std::fprintf(stderr, "GLFW error %d: %s\n", error, description);
}

}  // namespace

// ---------------------------------------------------------------------------
// AppState
// ---------------------------------------------------------------------------

void AppState::regenerate() { sketch = generateSketch(project); }

void AppState::markDirty() {
    dirty = true;
    regenerate();
}

void AppState::setStatus(const std::string& message, bool error, const std::string& detail) {
    status = message;
    statusIsError = error;
    statusDetail = detail;
}

void AppState::assignBoard(const DetectedBoard& board) {
    project.board.port = board.port.path;
    project.board.autoAssigned = false;
    if (!board.boardId.empty() && board.boardId != project.board.boardId) {
        project.board.boardId = board.boardId;
        const BoardDefinition& definition = boardById(board.boardId);
        project.board.uploadSpeed = definition.defaultUploadSpeed;
        project.board.cpuFrequency = definition.cpuFrequencies.back();
        project.board.flashSize = definition.flashSizes.front();
        project.board.pruneUnavailablePins();
    }
    setStatus("Master node bound to " + board.port.path);
    markDirty();
}

void AppState::syncDetectedBoard() {
    const uint64_t revision = detector.revision();
    const bool changed = revision != lastDetectorRevision;
    lastDetectorRevision = revision;

    const std::vector<DetectedBoard> detected = detector.boards();
    const bool portStillPresent =
        std::any_of(detected.begin(), detected.end(),
                    [this](const DetectedBoard& board) { return board.port.path == project.board.port; });

    if (!portStillPresent && project.board.autoAssigned) {
        project.board.port.clear();
        if (monitor.isConnected()) monitor.disconnect();
    }
    if (!autoAssignBoard || portStillPresent) return;

    for (const auto& board : detected) {
        if (!board.isEsp32()) continue;
        project.board.port = board.port.path;
        project.board.autoAssigned = true;
        if (board.boardId != project.board.boardId) {
            project.board.boardId = board.boardId;
            const BoardDefinition& definition = boardById(board.boardId);
            project.board.uploadSpeed = definition.defaultUploadSpeed;
            project.board.cpuFrequency = definition.cpuFrequencies.back();
            project.board.flashSize = definition.flashSizes.front();
            project.board.pruneUnavailablePins();
        }
        setStatus("Detected " + boardById(board.boardId).chip + " on " + board.port.path);
        regenerate();
        return;
    }

    if (changed && project.board.port.empty()) setStatus("Waiting for a board");
}

bool AppState::compile(bool upload) {
    regenerate();
    if (!sketch.ok()) {
        setStatus("Fix the graph errors before building", true, sketch.errors.front());
        return false;
    }
    if (!toolchain.available()) {
        setStatus("arduino-cli was not found; set its path in Tools", true);
        return false;
    }
    if (upload && project.board.port.empty()) {
        setStatus("No board selected to flash", true);
        return false;
    }

    const bool wasConnected = monitor.isConnected();
    if (upload && wasConnected) monitor.disconnect();

    if (!toolchain.buildAndUpload(project, sketch.code, upload)) {
        setStatus("A build is already running", true);
        return false;
    }
    setStatus(upload ? "Flashing " + project.board.port : "Compiling sketch");
    return true;
}

void AppState::toggleSerialMonitor() {
    if (monitor.isConnected()) {
        monitor.disconnect();
        setStatus("Serial monitor closed");
        return;
    }
    if (project.board.port.empty()) {
        setStatus("No board selected", true);
        return;
    }
    if (monitor.connect(project.board.port, project.board.serialBaud)) {
        setStatus("Serial monitor open on " + project.board.port);
    } else {
        setStatus("Cannot open " + project.board.port, true, monitor.lastError());
    }
}

bool AppState::newProject() {
    project.reset();
    projectPath.clear();
    selectedNode = kBoardNodeId;
    dirty = false;
    regenerate();
    setStatus("New project");
    return true;
}

bool AppState::openProject(const std::string& path) {
    std::string error;
    if (!project.loadFromFile(path, error)) {
        setStatus("Cannot open project", true, error);
        return false;
    }
    projectPath = path;
    selectedNode = kBoardNodeId;
    dirty = false;
    regenerate();
    setStatus("Opened " + path);
    return true;
}

bool AppState::saveProject(const std::string& path) {
    std::string error;
    if (!project.saveToFile(path, error)) {
        setStatus("Cannot save project", true, error);
        return false;
    }
    projectPath = path;
    dirty = false;
    setStatus("Saved " + path);
    return true;
}

std::string AppState::defaultProjectPath() const {
    return (configDirectory() / "project.electro.json").string();
}

// ---------------------------------------------------------------------------
// Application
// ---------------------------------------------------------------------------

Application::Application() = default;

Application::~Application() { shutdown(); }

int Application::run() {
    if (!initialize()) return 1;

    while (!glfwWindowShouldClose(window_)) {
        glfwPollEvents();
        frame();
    }

    shutdown();
    return 0;
}

bool Application::initialize() {
    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit()) {
        std::fprintf(stderr, "Failed to initialise GLFW\n");
        return false;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
#endif

    window_ = glfwCreateWindow(1600, 960, "Electro - node based ESP32 programming", nullptr, nullptr);
    if (window_ == nullptr) {
        std::fprintf(stderr, "Failed to create a window\n");
        glfwTerminate();
        return false;
    }
    glfwMakeContextCurrent(window_);
    glfwSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    iniPath_ = (configDirectory() / "imgui.ini").string();
    io.IniFilename = iniPath_.c_str();

    ui::applyTheme();
    ImGui_ImplGlfw_InitForOpenGL(window_, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    nodeEditorSettingsPath_ = (configDirectory() / "canvas.json").string();
    ed::Config config;
    config.SettingsFile = nodeEditorSettingsPath_.c_str();
    state_.editor = ed::CreateEditor(&config);

    state_.detector.start();
    state_.toolchain.detect();
    state_.regenerate();
    if (!state_.toolchain.available()) {
        state_.setStatus("arduino-cli not found - install it to compile and flash", true);
    }
    return true;
}

void Application::shutdown() {
    if (window_ == nullptr) return;

    state_.monitor.disconnect();
    state_.detector.stop();

    if (state_.editor != nullptr) {
        ed::DestroyEditor(state_.editor);
        state_.editor = nullptr;
    }
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window_);
    window_ = nullptr;
    glfwTerminate();
}

void Application::frame() {
    state_.syncDetectedBoard();

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    drawDockSpace();
    ui::drawNodeEditorPanel(state_);
    ui::drawBoardPanel(state_);
    ui::drawInspectorPanel(state_);
    ui::drawCodePanel(state_);
    ui::drawSerialMonitorPanel(state_);
    drawFileDialog();

    ImGui::Render();
    int width = 0;
    int height = 0;
    glfwGetFramebufferSize(window_, &width, &height);
    glViewport(0, 0, width, height);
    glClearColor(0.06f, 0.07f, 0.09f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    glfwSwapBuffers(window_);
}

void Application::drawDockSpace() {
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    ImGui::SetNextWindowViewport(viewport->ID);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));

    const ImGuiWindowFlags flags = ImGuiWindowFlags_MenuBar | ImGuiWindowFlags_NoDocking |
                                   ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse |
                                   ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                                   ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus;
    ImGui::Begin("ElectroRoot", nullptr, flags);
    ImGui::PopStyleVar(3);

    drawMenuBar();
    drawToolbar();

    const ImGuiID dockspaceId = ImGui::GetID("ElectroDockSpace");
    if (!layoutInitialized_ && ImGui::DockBuilderGetNode(dockspaceId) == nullptr) {
        layoutInitialized_ = true;
        ImGui::DockBuilderRemoveNode(dockspaceId);
        ImGui::DockBuilderAddNode(dockspaceId, ImGuiDockNodeFlags_DockSpace);
        ImGui::DockBuilderSetNodeSize(dockspaceId, ImGui::GetContentRegionAvail());

        ImGuiID left = 0;
        ImGuiID right = 0;
        ImGuiID bottom = 0;
        ImGui::DockBuilderSplitNode(dockspaceId, ImGuiDir_Left, 0.24f, &left, &right);
        ImGuiID rightBottom = 0;
        ImGui::DockBuilderSplitNode(right, ImGuiDir_Down, 0.30f, &rightBottom, &right);
        ImGuiID farRight = 0;
        ImGui::DockBuilderSplitNode(right, ImGuiDir_Right, 0.28f, &farRight, &right);
        bottom = rightBottom;

        ImGui::DockBuilderDockWindow("Board", left);
        ImGui::DockBuilderDockWindow("Graph", right);
        ImGui::DockBuilderDockWindow("Inspector", farRight);
        ImGui::DockBuilderDockWindow("Generated code", farRight);
        ImGui::DockBuilderDockWindow("Serial monitor", bottom);
        ImGui::DockBuilderDockWindow("Build log", bottom);
        ImGui::DockBuilderFinish(dockspaceId);
    }
    ImGui::DockSpace(dockspaceId, ImVec2(0.0f, -ImGui::GetFrameHeightWithSpacing()), ImGuiDockNodeFlags_None);

    drawStatusBar();
    ImGui::End();
}

void Application::drawMenuBar() {
    if (!ImGui::BeginMenuBar()) return;

    if (ImGui::BeginMenu("File")) {
        if (ImGui::MenuItem("New", "Ctrl+N")) state_.newProject();
        if (ImGui::MenuItem("Open...", "Ctrl+O")) {
            showFileDialog_ = true;
            fileDialogIsSave_ = false;
            fileDialogPath_ = state_.projectPath.empty() ? state_.defaultProjectPath() : state_.projectPath;
        }
        if (ImGui::MenuItem("Save", "Ctrl+S")) {
            if (state_.projectPath.empty()) {
                showFileDialog_ = true;
                fileDialogIsSave_ = true;
                fileDialogPath_ = state_.defaultProjectPath();
            } else {
                state_.saveProject(state_.projectPath);
            }
        }
        if (ImGui::MenuItem("Save as...")) {
            showFileDialog_ = true;
            fileDialogIsSave_ = true;
            fileDialogPath_ = state_.projectPath.empty() ? state_.defaultProjectPath() : state_.projectPath;
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Quit")) glfwSetWindowShouldClose(window_, GLFW_TRUE);
        ImGui::EndMenu();
    }

    if (ImGui::BeginMenu("Board")) {
        if (ImGui::MenuItem("Rescan ports")) state_.detector.refreshNow();
        ImGui::MenuItem("Auto assign detected board", nullptr, &state_.autoAssignBoard);
        ImGui::EndMenu();
    }

    if (ImGui::BeginMenu("Tools")) {
        const std::string version = state_.toolchain.version();
        ImGui::TextDisabled("%s", version.empty() ? "arduino-cli not found" : version.c_str());
        ImGui::Separator();
        static std::string cliPath;
        if (cliPath.empty()) cliPath = state_.toolchain.cliPath();
        ImGui::SetNextItemWidth(320.0f);
        if (ImGui::InputText("arduino-cli path", &cliPath, ImGuiInputTextFlags_EnterReturnsTrue)) {
            state_.toolchain.setCliPath(cliPath);
        }
        if (ImGui::MenuItem("Re-detect toolchain")) {
            state_.toolchain.detect();
            cliPath = state_.toolchain.cliPath();
        }
        const bool coreInstalled = state_.toolchain.esp32CoreInstalled();
        if (ImGui::MenuItem(coreInstalled ? "esp32 core installed" : "Install esp32 core", nullptr, false,
                            state_.toolchain.available() && !coreInstalled && !state_.toolchain.busy())) {
            state_.toolchain.installEsp32Core();
        }
        ImGui::EndMenu();
    }

    ImGui::EndMenuBar();
}

void Application::drawToolbar() {
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(12.0f, 6.0f));
    ImGui::Indent(8.0f);
    ImGui::BeginGroup();

    const bool busy = state_.toolchain.busy();
    if (busy) ImGui::BeginDisabled();
    if (ImGui::Button("Verify")) state_.compile(false);
    ImGui::SameLine();
    if (ImGui::Button("Flash")) state_.compile(true);
    if (busy) ImGui::EndDisabled();

    ImGui::SameLine();
    if (ImGui::Button(state_.monitor.isConnected() ? "Close monitor" : "Open monitor")) {
        state_.toggleSerialMonitor();
    }

    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();
    const BoardDefinition& definition = boardById(state_.project.board.boardId);
    ImGui::Text("%s", definition.chip.c_str());
    ImGui::SameLine();
    if (state_.project.board.port.empty()) {
        ImGui::TextColored(ImVec4(0.92f, 0.62f, 0.42f, 1.0f), "no board");
    } else {
        ImGui::TextColored(ImVec4(0.45f, 0.83f, 0.55f, 1.0f), "%s", state_.project.board.port.c_str());
    }

    ImGui::EndGroup();
    ImGui::Unindent(8.0f);
    ImGui::PopStyleVar();
    ImGui::Separator();
}

void Application::drawStatusBar() {
    ImGui::Separator();
    if (state_.statusIsError) {
        ImGui::TextColored(ImVec4(0.92f, 0.42f, 0.42f, 1.0f), "%s", state_.status.c_str());
    } else {
        ImGui::TextUnformatted(state_.status.c_str());
    }
    if (!state_.statusDetail.empty() && ImGui::IsItemHovered()) {
        ImGui::SetTooltip("%s", state_.statusDetail.c_str());
    }
    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();
    ImGui::TextDisabled("%s%s", state_.projectPath.empty() ? "untitled" : state_.projectPath.c_str(),
                        state_.dirty ? " *" : "");
}

void Application::drawFileDialog() {
    if (showFileDialog_) {
        ImGui::OpenPopup(fileDialogIsSave_ ? "Save project" : "Open project");
        showFileDialog_ = false;
    }

    const ImVec2 center = ImGui::GetMainViewport()->GetCenter();
    ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    for (const char* title : {"Save project", "Open project"}) {
        if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) continue;
        ImGui::TextUnformatted("Project file path");
        ImGui::SetNextItemWidth(520.0f);
        ImGui::InputText("##path", &fileDialogPath_);
        ImGui::Spacing();
        if (ImGui::Button("Confirm", ImVec2(120.0f, 0.0f))) {
            const bool saving = std::string(title) == "Save project";
            if (saving) {
                state_.saveProject(fileDialogPath_);
            } else {
                state_.openProject(fileDialogPath_);
            }
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(120.0f, 0.0f))) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
}

}  // namespace electro
