#pragma once

#include <string>
#include <vector>

#include "core/CodeGen.h"
#include "core/Graph.h"
#include "services/BoardDetector.h"
#include "services/SerialMonitor.h"
#include "services/Toolchain.h"

namespace ax::NodeEditor {
struct EditorContext;
}

namespace electro {

/// Everything the panels need. Owned by Application, passed to the UI by reference.
struct AppState {
    Project project;
    BoardDetector detector;
    SerialMonitor monitor;
    Toolchain toolchain;

    GeneratedSketch sketch;
    ax::NodeEditor::EditorContext* editor = nullptr;

    int selectedNode = kBoardNodeId;
    std::string projectPath;
    std::string status = "Ready";
    std::string statusDetail;
    bool statusIsError = false;
    bool dirty = false;

    /// Automatically bind the master node to the first detected ESP32.
    bool autoAssignBoard = true;
    uint64_t lastDetectorRevision = 0;
    /// Pending canvas position for a node about to be created from the palette.
    float paletteDropX = 320.0f;
    float paletteDropY = 320.0f;

    // Serial monitor UI state
    std::string serialInput;
    bool serialAutoScroll = true;
    bool serialAppendNewline = true;
    bool showTimestamps = false;

    void regenerate();
    void markDirty();
    void setStatus(const std::string& message, bool error = false, const std::string& detail = {});

    /// Applies detector results to the master node when auto-assign is on.
    void syncDetectedBoard();
    /// Binds the master node to an explicit detection result.
    void assignBoard(const DetectedBoard& board);

    bool compile(bool upload);
    void toggleSerialMonitor();

    bool newProject();
    bool openProject(const std::string& path);
    bool saveProject(const std::string& path);
    std::string defaultProjectPath() const;
};

}  // namespace electro
