#include "editor.h"

#include "app.h"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace editor {
namespace {

bool sameRobot(const RobotDesc& a, const RobotDesc& b, bool ignorePose) {
    return a.id == b.id && a.name == b.name && a.path == b.path && a.position == b.position && a.yaw == b.yaw &&
           (ignorePose || (a.initPose == b.initPose && a.ctrl == b.ctrl)) && a.gains == b.gains && a.policy == b.policy &&
           a.hidden == b.hidden && a.folder == b.folder && a.servoPreset == b.servoPreset && a.jointServo == b.jointServo &&
           a.collisionGroups == b.collisionGroups && a.contactStiffness == b.contactStiffness && a.frictionScale == b.frictionScale;
}

// 0: same scene, 1: only differences that are not edits (joint poses streamed from the hardware), 2: an edit.
int compare(const Snapshot& s, const PhysicsWorld& w, bool hardwareLive) {
    if (s.objects != w.objects()) return 2;
    size_t n = 0;
    bool poseOnly = false;
    for (const RobotDesc& r : w.robots()) {
        if (r.transient) continue;
        if (n >= s.robots.size()) return 2;
        const RobotDesc& o = s.robots[n++];
        if (sameRobot(o, r, false)) continue;
        if (hardwareLive && sameRobot(o, r, true)) poseOnly = true;
        else return 2;
    }
    if (n != s.robots.size()) return 2;
    return poseOnly ? 1 : 0;
}

void storeSelection(const App& a, Snapshot& s) {
    s.body = a.selectedBody;
    s.robot = a.selectedRobot;
    s.bodies.assign(a.editor.bodies.begin(), a.editor.bodies.end());
    s.robotSel.assign(a.editor.robots.begin(), a.editor.robots.end());
}

void capture(const App& a, Snapshot& s) {
    a.physics.editorState(s.objects, s.robots);
    storeSelection(a, s);
}

template <class T>
const T* byId(const std::vector<T>& v, uint32_t id) {
    for (const T& x : v)
        if (x.id == id) return &x;
    return nullptr;
}

// What changed from `before` to `after`, for the Edit menu and the toast ("Move Box.003", "Delete 3 items").
std::string describe(const Snapshot& before, const Snapshot& after) {
    int added = 0, removed = 0, moved = 0, edited = 0;
    std::string name;
    auto note = [&](const std::string& n) { if (name.empty()) name = n; };
    for (const PhysicsObject& o : after.objects) {
        const PhysicsObject* b = byId(before.objects, o.id);
        if (!b) { added++; note(o.name); continue; }
        if (*b == o) continue;
        PhysicsObject t = *b;
        t.position = o.position;
        t.rotation = o.rotation;
        if (t == o) moved++; else edited++;
        note(o.name);
    }
    for (const PhysicsObject& o : before.objects)
        if (!byId(after.objects, o.id)) { removed++; note(o.name); }
    for (const RobotDesc& r : after.robots) {
        const RobotDesc* b = byId(before.robots, r.id);
        if (!b) { added++; note(r.name); continue; }
        if (sameRobot(*b, r, false)) continue;
        RobotDesc t = *b;
        t.position = r.position;
        t.yaw = r.yaw;
        if (sameRobot(t, r, false)) moved++; else edited++;
        note(r.name);
    }
    for (const RobotDesc& r : before.robots)
        if (!byId(after.robots, r.id)) { removed++; note(r.name); }
    int total = added + removed + moved + edited;
    const char* verb = added ? "Add" : removed ? "Delete" : edited ? "Edit" : "Move";
    if (added && removed) verb = "Change";
    if (total <= 1) return std::string(verb) + " " + name;
    char buf[64];
    snprintf(buf, sizeof(buf), "%s %d items", verb, total);
    return buf;
}

void restore(App& a, const Snapshot& s) {
    a.physics.restoreEditorState(s.objects, s.robots);
    a.physDrag = {};
    a.xgizmo.active = tgizmo::kNone;
    State& e = a.editor;
    a.selectedBody = s.body;
    a.selectedRobot = s.robot;
    e.bodies = {s.bodies.begin(), s.bodies.end()};
    e.robots = {s.robotSel.begin(), s.robotSel.end()};
    e.prevBody = a.selectedBody;
    e.prevRobot = a.selectedRobot;
    syncSelection(a);
    capture(a, e.last);  // (as restored: gears already re-solved their meshing)
    e.haveLast = true;
    e.settle = 0;
}

bool editing(App& a, const char* what) {
    if (!a.physics.simulating()) return true;
    a.toast(std::string("Stop the simulation (Esc) to ") + what);
    return false;
}

float yawOf(const glm::quat& q) {
    glm::vec3 x = q * glm::vec3(1, 0, 0);
    return std::atan2(x.y, x.x);
}

}  // namespace

// ------------------------------------------------------------------ history
void tick(App& a) {
    syncSelection(a);
    State& e = a.editor;
    PhysicsWorld& w = a.physics;
    if (!e.haveLast || e.settle > 0) {
        capture(a, e.last);
        e.haveLast = true;
        if (e.settle > 0) e.settle--;
        return;
    }
    bool busy = ImGui::IsAnyItemActive() || ImGui::IsMouseDown(ImGuiMouseButton_Left) ||
                ImGui::IsMouseDown(ImGuiMouseButton_Right) || a.physDrag.active || a.xgizmo.active != tgizmo::kNone;
    if (busy) return;
    w.prepareEdits();  // (an edit's consequences, e.g. a gear kept in mesh, belong to the same step)
    int d = compare(e.last, w, a.hardware.connected());
    if (d == 0) {
        storeSelection(a, e.last);  // (undo brings back the selection of that moment)
        return;
    }
    Snapshot cur;
    capture(a, cur);
    if (d == 1) {
        e.last = std::move(cur);
        return;
    }
    e.last.label = describe(e.last, cur);
    e.undo.push_back(std::move(e.last));
    if (e.undo.size() > e.maxSteps) e.undo.erase(e.undo.begin());
    e.redo.clear();
    e.last = std::move(cur);
    e.version++;
}

bool undo(App& a) {
    State& e = a.editor;
    if (e.undo.empty()) {
        a.toast("Nothing to undo");
        return false;
    }
    Snapshot target = std::move(e.undo.back());
    e.undo.pop_back();
    Snapshot cur;
    capture(a, cur);
    cur.label = target.label;
    std::string label = target.label;
    e.redo.push_back(std::move(cur));
    restore(a, target);
    a.toast("Undo: " + label);
    e.version++;
    return true;
}

bool redo(App& a) {
    State& e = a.editor;
    if (e.redo.empty()) {
        a.toast("Nothing to redo");
        return false;
    }
    Snapshot target = std::move(e.redo.back());
    e.redo.pop_back();
    Snapshot cur;
    capture(a, cur);
    cur.label = target.label;
    std::string label = target.label;
    e.undo.push_back(std::move(cur));
    restore(a, target);
    a.toast("Redo: " + label);
    e.version++;
    return true;
}

std::string undoLabel(const App& a) { return a.editor.undo.empty() ? "" : a.editor.undo.back().label; }
std::string redoLabel(const App& a) { return a.editor.redo.empty() ? "" : a.editor.redo.back().label; }

// ------------------------------------------------------------------ selection
void syncSelection(App& a) {
    State& e = a.editor;
    if (a.selectedBody != e.prevBody || a.selectedRobot != e.prevRobot) {  // set directly by other code
        // (it selects one item: when it set an object and left the robot as it was, or the reverse, the item it set wins)
        if (a.selectedBody && a.selectedRobot) {
            if (a.selectedRobot != e.prevRobot && a.selectedBody == e.prevBody) a.selectedBody = 0;
            else a.selectedRobot = 0;
        }
        e.bodies.clear();
        e.robots.clear();
        if (a.selectedBody) e.bodies.insert(a.selectedBody);
        if (a.selectedRobot) e.robots.insert(a.selectedRobot);
    }
    PhysicsWorld& w = a.physics;
    for (auto it = e.bodies.begin(); it != e.bodies.end();) it = w.find(*it) ? std::next(it) : e.bodies.erase(it);
    for (auto it = e.robots.begin(); it != e.robots.end();) it = w.findRobot(*it) ? std::next(it) : e.robots.erase(it);
    if (a.selectedBody && !e.bodies.count(a.selectedBody)) a.selectedBody = 0;
    if (a.selectedRobot && !e.robots.count(a.selectedRobot)) a.selectedRobot = 0;
    if (!a.selectedBody && !a.selectedRobot) {  // the primary went away: another selected item takes over
        if (!e.bodies.empty()) a.selectedBody = *e.bodies.begin();
        else if (!e.robots.empty()) a.selectedRobot = *e.robots.begin();
    }
    e.prevBody = a.selectedBody;
    e.prevRobot = a.selectedRobot;
}

void select(App& a, uint32_t body, uint32_t robot, Pick mode) {
    syncSelection(a);
    State& e = a.editor;
    bool sel = body ? e.bodies.count(body) > 0 : robot ? e.robots.count(robot) > 0 : false;
    if (mode == Pick::Toggle && sel) {
        if (body) e.bodies.erase(body);
        if (robot) e.robots.erase(robot);
        if (a.selectedBody == body && body) a.selectedBody = 0;
        if (a.selectedRobot == robot && robot) a.selectedRobot = 0;
        if (!a.selectedBody && !a.selectedRobot) {
            if (!e.bodies.empty()) a.selectedBody = *e.bodies.begin();
            else if (!e.robots.empty()) a.selectedRobot = *e.robots.begin();
        }
    } else {
        bool keep = mode == Pick::Toggle || mode == Pick::Add || (mode == Pick::KeepGroup && sel);
        if (!keep) {
            e.bodies.clear();
            e.robots.clear();
        }
        if (body) e.bodies.insert(body);
        if (robot) e.robots.insert(robot);
        // The primary is one item: the one just clicked (the Properties pages edit it).
        a.selectedBody = body;
        a.selectedRobot = body ? 0 : robot;
    }
    e.prevBody = a.selectedBody;
    e.prevRobot = a.selectedRobot;
}

void clearSelection(App& a) {
    a.editor.bodies.clear();
    a.editor.robots.clear();
    a.selectedBody = a.selectedRobot = 0;
    a.editor.prevBody = a.editor.prevRobot = 0;
}

void selectAll(App& a) {
    State& e = a.editor;
    for (const PhysicsObject& o : a.physics.objects())
        if (!o.hidden) e.bodies.insert(o.id);
    for (const RobotDesc& r : a.physics.robots())
        if (!r.transient && !r.hidden) e.robots.insert(r.id);
    if (!a.selectedBody && !a.selectedRobot) {
        if (!e.bodies.empty()) a.selectedBody = *e.bodies.begin();
        else if (!e.robots.empty()) a.selectedRobot = *e.robots.begin();
    }
    e.prevBody = a.selectedBody;
    e.prevRobot = a.selectedRobot;
}

bool isSelectedBody(const App& a, uint32_t id) { return id && a.editor.bodies.count(id); }
bool isSelectedRobot(const App& a, uint32_t id) { return id && a.editor.robots.count(id); }
int selectionCount(const App& a) { return (int)(a.editor.bodies.size() + a.editor.robots.size()); }

// ------------------------------------------------------------------ editing the selection
void deleteSelection(App& a) {
    syncSelection(a);
    State& e = a.editor;
    PhysicsWorld& w = a.physics;
    for (uint32_t id : e.bodies) {
        w.remove(id);
        if (a.physDrag.id == id) a.physDrag = {};
    }
    for (uint32_t id : e.robots) w.removeRobot(id);
    clearSelection(a);
}

void duplicateSelection(App& a) {
    if (!editing(a, "duplicate")) return;
    syncSelection(a);
    State& e = a.editor;
    PhysicsWorld& w = a.physics;
    std::vector<uint32_t> bodies(e.bodies.begin(), e.bodies.end()), robots(e.robots.begin(), e.robots.end());
    uint32_t primaryBody = a.selectedBody, primaryRobot = a.selectedRobot;
    clearSelection(a);
    uint32_t newPrimaryBody = 0, newPrimaryRobot = 0;
    for (uint32_t id : bodies) {
        uint32_t n = bodies.size() == 1 ? w.duplicate(id) : 0;  // (one object: stacked on top, as before)
        if (!n)
            if (const PhysicsObject* o = w.find(id)) {
                PhysicsObject c = *o;
                c.position += glm::vec3(0.5f, 0.5f, 0.0f);
                n = w.addObject(c);
            }
        if (n) e.bodies.insert(n);
        if (id == primaryBody) newPrimaryBody = n;
    }
    for (uint32_t id : robots)
        if (const RobotDesc* r = w.findRobot(id)) {
            RobotDesc c = *r;
            c.position += glm::vec3(1.0f, 0.0f, 0.0f);
            uint32_t n = w.addRobotCopy(c);
            e.robots.insert(n);
            if (id == primaryRobot) newPrimaryRobot = n;
        }
    a.selectedBody = newPrimaryBody;
    a.selectedRobot = newPrimaryBody ? 0 : newPrimaryRobot;
    e.prevBody = a.selectedBody;
    e.prevRobot = a.selectedRobot;
    syncSelection(a);
    w.changed();
}

void copySelection(App& a) {
    syncSelection(a);
    State& e = a.editor;
    if (e.bodies.empty() && e.robots.empty()) return;
    e.clipObjects.clear();
    e.clipRobots.clear();
    for (const PhysicsObject& o : a.physics.objects())  // (in scene order)
        if (e.bodies.count(o.id)) e.clipObjects.push_back(o);
    for (const RobotDesc& r : a.physics.robots())
        if (e.robots.count(r.id)) e.clipRobots.push_back(r);
    e.pasteCount = 0;
    char buf[64];
    snprintf(buf, sizeof(buf), "Copied %zu item%s", e.clipObjects.size() + e.clipRobots.size(),
             e.clipObjects.size() + e.clipRobots.size() == 1 ? "" : "s");
    a.toast(buf);
}

void paste(App& a) {
    State& e = a.editor;
    if (e.clipObjects.empty() && e.clipRobots.empty()) {
        a.toast("Nothing copied yet (Ctrl+C)");
        return;
    }
    if (!editing(a, "paste")) return;
    PhysicsWorld& w = a.physics;
    e.pasteCount++;
    glm::vec3 off(0.5f * e.pasteCount, 0.5f * e.pasteCount, 0.0f);  // (beside the originals, each paste further)
    clearSelection(a);
    for (PhysicsObject o : e.clipObjects) {
        o.position += off;
        o.hidden = false;
        e.bodies.insert(w.addObject(o));
    }
    for (RobotDesc r : e.clipRobots) {
        r.position += off;
        r.hidden = false;
        e.robots.insert(w.addRobotCopy(r));
    }
    if (!e.bodies.empty()) a.selectedBody = *e.bodies.begin();
    else if (!e.robots.empty()) a.selectedRobot = *e.robots.begin();
    e.prevBody = a.selectedBody;
    e.prevRobot = a.selectedRobot;
    w.changed();
}

void setHidden(App& a, bool hidden) {
    syncSelection(a);
    PhysicsWorld& w = a.physics;
    for (uint32_t id : a.editor.bodies)
        if (PhysicsObject* o = w.find(id)) o->hidden = hidden;
    for (uint32_t id : a.editor.robots)
        if (RobotDesc* r = w.findRobot(id)) r->hidden = hidden;
}

void focusSelection(App& a) {
    syncSelection(a);
    State& e = a.editor;
    PhysicsWorld& w = a.physics;
    glm::vec3 lo(1e30f), hi(-1e30f);
    int n = 0;
    auto add = [&](const glm::vec3& p, float r) { lo = glm::min(lo, p - r); hi = glm::max(hi, p + r); n++; };
    for (uint32_t id : e.bodies) {
        glm::vec3 p;
        glm::quat q;
        const PhysicsObject* o = w.find(id);
        if (o && w.pose(id, p, q)) add(p, std::max(o->size.x, std::max(o->size.y, o->size.z)));
    }
    for (uint32_t id : e.robots) {
        const RobotDesc* r = w.findRobot(id);
        glm::vec3 p;
        glm::quat q;
        if (r) add(w.robotBase(id, p, q) && w.simulating() ? p : r->position + glm::vec3(0, 0, 0.4f), 0.6f);
    }
    if (!n) return;
    a.followBlender = false;
    a.camera.pivot = (lo + hi) * 0.5f;
    a.camera.distance = std::clamp(glm::length(hi - lo) * 1.6f, 1.0f, 200.0f);
}

// ------------------------------------------------------------------ outliner groups
std::vector<std::string> folders(const App& a) {
    std::vector<std::string> out;
    auto add = [&](const std::string& f) {
        if (!f.empty() && std::find(out.begin(), out.end(), f) == out.end()) out.push_back(f);
    };
    for (const PhysicsObject& o : a.physics.objects()) add(o.folder);
    for (const RobotDesc& r : a.physics.robots())
        if (!r.transient) add(r.folder);
    return out;
}

std::string groupSelection(App& a) {
    syncSelection(a);
    if (!selectionCount(a)) return "";
    std::vector<std::string> have = folders(a);
    std::string name;
    for (int n = 1;; n++) {
        name = "Group " + std::to_string(n);
        if (std::find(have.begin(), have.end(), name) == have.end()) break;
    }
    moveToFolder(a, name);
    return name;
}

void moveToFolder(App& a, const std::string& folder) {
    syncSelection(a);
    PhysicsWorld& w = a.physics;
    for (uint32_t id : a.editor.bodies)
        if (PhysicsObject* o = w.find(id)) o->folder = folder;
    for (uint32_t id : a.editor.robots)
        if (RobotDesc* r = w.findRobot(id)) r->folder = folder;
}

void selectFolder(App& a, const std::string& folder, bool add) {
    if (!add) clearSelection(a);
    uint32_t firstBody = 0, firstRobot = 0;
    for (const PhysicsObject& o : a.physics.objects())
        if (o.folder == folder) {
            a.editor.bodies.insert(o.id);
            if (!firstBody) firstBody = o.id;
        }
    for (const RobotDesc& r : a.physics.robots())
        if (!r.transient && r.folder == folder) {
            a.editor.robots.insert(r.id);
            if (!firstRobot) firstRobot = r.id;
        }
    if (!a.selectedBody && !a.selectedRobot) {  // (the active item: the group's first)
        a.selectedBody = firstBody;
        a.selectedRobot = firstBody ? 0 : firstRobot;
    }
    a.editor.prevBody = a.selectedBody;
    a.editor.prevRobot = a.selectedRobot;
}

void renameFolder(App& a, const std::string& from, const std::string& to) {
    if (from.empty() || from == to) return;
    PhysicsWorld& w = a.physics;
    for (const PhysicsObject& o : w.objects())
        if (o.folder == from) w.find(o.id)->folder = to;
    for (const RobotDesc& r : w.robots())
        if (r.folder == from) w.findRobot(r.id)->folder = to;
}

void ungroup(App& a, const std::string& folder) { renameFolder(a, folder, std::string()); }

void deleteFolder(App& a, const std::string& folder) {
    selectFolder(a, folder, false);
    deleteSelection(a);
}

// ------------------------------------------------------------------ snapping, group moves
bool snapping(const App& a, bool ctrl) { return a.editor.snap != ctrl; }
float snapTo(float x, float step) { return step > 0.0f ? std::round(x / step) * step : x; }

void beginGroup(App& a) {
    syncSelection(a);
    State& e = a.editor;
    e.group.clear();
    PhysicsWorld& w = a.physics;
    for (uint32_t id : e.bodies)
        if (id != a.selectedBody)
            if (const PhysicsObject* o = w.find(id)) e.group.push_back({id, 0, o->position, o->rotation, 0.0f});
    for (uint32_t id : e.robots)
        if (id != a.selectedRobot || a.selectedBody)
            if (const RobotDesc* r = w.findRobot(id)) e.group.push_back({0, id, r->position, glm::quat(1, 0, 0, 0), r->yaw});
}

void moveGroup(App& a, const glm::vec3& pivot, const glm::vec3& delta, const glm::quat& dq) {
    PhysicsWorld& w = a.physics;
    bool changed = false;
    float dyaw = yawOf(dq);
    for (const State::Start& s : a.editor.group) {
        glm::vec3 p = pivot + delta + dq * (s.pos - pivot);
        if (PhysicsObject* o = s.body ? w.find(s.body) : nullptr) {
            glm::quat r = glm::normalize(dq * s.rot);
            if (o->position != p || o->rotation != r) changed = true;
            o->position = p;
            o->rotation = r;
        } else if (RobotDesc* rd = s.robot ? w.findRobot(s.robot) : nullptr) {
            if (rd->position != p || rd->yaw != s.yaw + dyaw) changed = true;
            rd->position = p;
            rd->yaw = s.yaw + dyaw;
        }
    }
    if (changed) w.changed();
}

}  // namespace editor
