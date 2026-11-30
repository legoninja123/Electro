#pragma once
// Editor basics on top of PhysicsWorld: undo / redo, multi-selection, copy / paste, grid snapping and moving a
// selected group together. The panels that use it (Outliner, Properties) are in gui.cpp.
#include "physics.h"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <string>
#include <unordered_set>
#include <vector>

struct App;

namespace editor {

// The editable scene at one moment, with what was selected then.
struct Snapshot {
    std::vector<PhysicsObject> objects;
    std::vector<RobotDesc> robots;
    uint32_t body = 0, robot = 0;  // primary selection
    std::vector<uint32_t> bodies, robotSel;
    std::string label;  // the edit that led away from this state ("Move Box.003")
};

struct State {
    // ---- history. Steps are recorded automatically: once an edit is finished (no mouse button held, no widget
    // being dragged or typed in) the scene is compared with the last recorded state.
    std::vector<Snapshot> undo, redo;
    Snapshot last;
    bool haveLast = false;
    int settle = 0;  // frames to adopt the scene as it is (after undo / redo, after the simulation)
    size_t maxSteps = 200;
    uint64_t version = 0;  // counts recorded edits, undos and redos (unsaved-changes check)

    // ---- selection: App::selectedBody / selectedRobot is the primary (active) item; these hold every selected one
    // (the primary included). Code that sets the primary directly selects just that.
    std::unordered_set<uint32_t> bodies, robots;
    uint32_t prevBody = 0, prevRobot = 0;

    // ---- clipboard
    std::vector<PhysicsObject> clipObjects;
    std::vector<RobotDesc> clipRobots;
    int pasteCount = 0;

    // ---- snapping (Ctrl inverts it while dragging)
    bool snap = false;
    float snapMove = 0.25f;     // metres
    float snapRotDeg = 15.0f;   // degrees

    // ---- group moves: where the other selected items started
    struct Start {
        uint32_t body = 0, robot = 0;
        glm::vec3 pos{0.0f};
        glm::quat rot{1, 0, 0, 0};
        float yaw = 0.0f;
    };
    std::vector<Start> group;
};

// Once per frame, between ImGui::NewFrame and the GUI (editor only: does nothing while simulating).
void tick(App& a);
bool undo(App& a);
bool redo(App& a);
std::string undoLabel(const App& a);  // "" = nothing to undo
std::string redoLabel(const App& a);

// ---- selection
enum class Pick { Replace, Toggle, Add, KeepGroup };  // KeepGroup: clicking a selected item keeps the group (drag it)
void select(App& a, uint32_t body, uint32_t robot, Pick mode = Pick::Replace);
void clearSelection(App& a);
void selectAll(App& a);
bool isSelectedBody(const App& a, uint32_t id);
bool isSelectedRobot(const App& a, uint32_t id);
int selectionCount(const App& a);
void syncSelection(App& a);  // keeps the sets in step with the primary and drops deleted items

// ---- editing the selection
void deleteSelection(App& a);
void duplicateSelection(App& a);
void copySelection(App& a);
void paste(App& a);
void setHidden(App& a, bool hidden);   // on every selected item

// ---- Outliner groups (folders): a name on each item; a group exists while it has items
std::vector<std::string> folders(const App& a);             // in the order they first appear
std::string groupSelection(App& a);                         // into a new group ("Group 1", ...); returns its name
void moveToFolder(App& a, const std::string& folder);       // the selection ("" = out of any group)
void selectFolder(App& a, const std::string& folder, bool add);
void renameFolder(App& a, const std::string& from, const std::string& to);
void ungroup(App& a, const std::string& folder);            // its items stay, the group goes
void deleteFolder(App& a, const std::string& folder);       // the group and everything in it
void focusSelection(App& a);           // camera orbits around the selection

// ---- snapping and group moves
bool snapping(const App& a, bool ctrl);  // snapping on for this drag
float snapTo(float x, float step);
// The primary item is being moved / rotated from (pivot, its start) by (delta, dq): the others follow.
void beginGroup(App& a);
void moveGroup(App& a, const glm::vec3& pivot, const glm::vec3& delta, const glm::quat& dq);
}  // namespace editor
