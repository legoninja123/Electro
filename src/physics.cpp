// MuJoCo backend of PhysicsWorld. The scene is described as MJCF (MuJoCo's XML), compiled into an mjModel and
// stepped at a fixed timestep. Every edit recompiles the model (a few ms for hundreds of bodies); during the
// simulation the current motion of every body is carried over to the new model, so objects can be added,
// removed or re-tuned live.
#include "physics.h"
#include "policy.h"
#include "urdf_fix.h"

#include <mujoco/mujoco.h>
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <filesystem>
#include <random>
#include <array>
#include <deque>
#include <atomic>
#include <mutex>
#include <sstream>
#include <fstream>
#include <chrono>
#include <cstdarg>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <thread>
#include <limits>
#include <memory>
#include <regex>
#include <unordered_map>
#include <set>

const char* shapeName(ShapeType s) {
    switch (s) {
        case ShapeType::Box: return "Box";
        case ShapeType::Sphere: return "Sphere";
        case ShapeType::Capsule: return "Capsule";
        case ShapeType::Cylinder: return "Cylinder";
        case ShapeType::Gear: return "Gear";
    }
    return "?";
}
const char* bodyTypeName(BodyType t) {
    switch (t) {
        case BodyType::Dynamic: return "Dynamic";
        case BodyType::Static: return "Static";
        case BodyType::Kinematic: return "Kinematic";
    }
    return "?";
}

namespace {
constexpr float kFrame = 1.0f / 60.0f;

struct SavedState {
    glm::vec3 pos, lin, ang;  // ang: body-local (MuJoCo free joint convention)
    glm::quat rot;
    bool hinge = false;       // a gear on a fixed axle: its angle and spin
    double hq = 0.0, hv = 0.0;
};

constexpr float kTwoPi = 6.28318530718f;

// Steel-like contact for gear teeth: stiff (as stiff as the timestep allows), no bounce.
float gearSolref(float timestep) { return std::max(0.004f, 2.0f * std::clamp(timestep, 0.0005f, 0.02f)); }
// Velocity servo gain of a gear motor: the full torque at 0.2 rad/s below the target speed.
float gearMotorKv(const GearParams& g) { return std::max(std::fabs(g.motorTorque), 1e-3f) / 0.2f; }

std::string fmt(const char* f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

glm::vec3 rotate(const mjtNum* xmat, const glm::vec3& v) {  // row-major 3x3
    return {float(xmat[0] * v.x + xmat[1] * v.y + xmat[2] * v.z), float(xmat[3] * v.x + xmat[4] * v.y + xmat[5] * v.z),
            float(xmat[6] * v.x + xmat[7] * v.y + xmat[8] * v.z)};
}
glm::vec3 rotateT(const mjtNum* xmat, const glm::vec3& v) {
    return {float(xmat[0] * v.x + xmat[3] * v.y + xmat[6] * v.z), float(xmat[1] * v.x + xmat[4] * v.y + xmat[7] * v.z),
            float(xmat[2] * v.x + xmat[5] * v.y + xmat[8] * v.z)};
}
glm::vec3 v3(const mjtNum* p) { return {float(p[0]), float(p[1]), float(p[2])}; }
}  // namespace

struct RobotJob {  // what a background compile needs to know about each robot
    uint32_t id;
    std::string path;
    glm::vec3 pos;
    float yaw;
    bool grip = false;   // PhysicsSettings::gripAssist
    int noslip = 0;
};

// URDF <limit effort velocity> per joint, read while loading (robot file -> joint -> limits).
struct JointLimitUrdf {
    float effort = 0.0f, velocity = 0.0f;
};
static std::mutex g_limitsLock;
static std::unordered_map<std::string, std::unordered_map<std::string, JointLimitUrdf>> g_urdfLimits;
static std::atomic<bool> g_useUrdfLimits{true};

// Grip assist on a fixed-base robot's colliding parts: torsional friction (condim 4), at least friction 1, stiffer
// and harder contacts. Only ever raises what the file has. Returns false for a floating-base robot (left as is).
static bool gripContacts(mjSpec* c) {
    for (mjsElement* je = mjs_firstElement(c, mjOBJ_JOINT); je; je = mjs_nextElement(c, je))
        if (mjs_asJoint(je)->type == mjJNT_FREE) return false;
    for (mjsElement* ge = mjs_firstElement(c, mjOBJ_GEOM); ge; ge = mjs_nextElement(c, ge)) {
        mjsGeom* g = mjs_asGeom(ge);
        if (g->contype == 0 && g->conaffinity == 0) continue;
        g->condim = std::max(g->condim, 4);
        g->friction[0] = std::max(g->friction[0], 1.0);
        g->friction[1] = std::max(g->friction[1], 0.02);
        if (g->solref[0] > 0.005) g->solref[0] = 0.005;  // (time constant; MuJoCo keeps it >= 2 steps)
        g->solimp[0] = std::max(g->solimp[0], 0.95);
        g->solimp[1] = std::max(g->solimp[1], 0.99);
    }
    return true;
}

// A robot file as a spec, ready to attach. URDFs are fixed up first (urdf_fix.h); then, from a test compile of
// the file alone: visual-only geoms carry no mass, collision copies of visible shapes are hidden (group 3), every
// body gets its computed mass and inertia written in (so they do not depend on the file's compiler options once
// attached), and a robot without actuators gets a position servo on each hinge / slide joint (stiffness from the
// joint's inertia for ~8 Hz, critically damped). warnings: what was guessed or dropped.
// Parts of one robot that already touch in its starting pose never collide with each other, like MoveIt's "default"
// collisions: URDFs approximate closed linkages (gripper four-bars) as overlapping links, and neighbouring links'
// meshes often overlap a little where they join. Left colliding, they push apart with huge forces from the first
// step. Checked at the zero pose and at the start pose (joints whose zero is at a limit: mid-range). Returns how many
// pairs of parts were set apart.
static int excludeTouchingAtRest(mjSpec* s) {
    mjSpec* c = mj_copySpec(s);
    mjModel* m = c ? mj_compile(c, nullptr) : nullptr;
    if (!m) {
        if (c) mj_deleteSpec(c);
        return 0;
    }
    mjData* d = mj_makeData(m);
    std::set<std::pair<int, int>> touching;
    auto collect = [&] {
        mj_forward(m, d);
        for (int i = 0; i < d->ncon; i++) {
            const mjContact& k = d->contact[i];
            if (k.exclude || k.geom[0] < 0 || k.geom[1] < 0) continue;
            int b1 = m->geom_bodyid[k.geom[0]], b2 = m->geom_bodyid[k.geom[1]];
            if (b1 == b2 || b1 == 0 || b2 == 0) continue;  // (the world: floors stay solid)
            touching.insert({std::min(b1, b2), std::max(b1, b2)});
        }
    };
    collect();
    for (int j = 0; j < m->njnt; j++) {
        int t = m->jnt_type[j];
        if ((t != mjJNT_HINGE && t != mjJNT_SLIDE) || !m->jnt_limited[j]) continue;
        double lo = m->jnt_range[2 * j], hi = m->jnt_range[2 * j + 1], q0 = m->qpos0[m->jnt_qposadr[j]];
        if (q0 <= lo + 1e-6 || q0 >= hi - 1e-6) d->qpos[m->jnt_qposadr[j]] = 0.5 * (lo + hi);
    }
    collect();
    int n = 0;
    for (auto [b1, b2] : touching) {
        const char* n1 = mj_id2name(m, mjOBJ_BODY, b1);
        const char* n2 = mj_id2name(m, mjOBJ_BODY, b2);
        if (!n1 || !n2 || !n1[0] || !n2[0]) continue;
        mjsExclude* ex = mjs_addExclude(s);
        mjs_setString(ex->bodyname1, n1);
        mjs_setString(ex->bodyname2, n2);
        n++;
    }
    mj_deleteData(d);
    mj_deleteModel(m);
    mj_deleteSpec(c);
    return n;
}

// An object's contact settings in MuJoCo terms. Collision collections -> contype = conaffinity = the collection bits
// (MuJoCo: two geoms collide when (contype1 & conaffinity2) | (contype2 & conaffinity1), i.e. when they share a bit).
static int objectContactBits(const PhysicsObject& o) {
    return o.collide ? (int)std::max<uint32_t>(o.collisionGroups & kAllCollisionGroups, 1u) : 0;
}
// Spin / rolling friction only act with more contact dimensions (4: + spin, 6: + rolling).
static int objectCondim(const PhysicsObject& o) {
    return o.rollingFriction > 0.0f ? 6 : o.spinFriction > 0.0f ? 4 : 3;
}
// Contact time constant: bounciness stiffens the contact (and lowers its damping); stiffness k = 1/tc^2, so x s
// stiffer = tc / sqrt(s). (MuJoCo keeps tc >= 2 time steps.)
static float objectContactTc(const PhysicsObject& o) {
    float b = std::clamp(o.bounciness, 0.0f, 1.0f);
    return (0.02f - 0.012f * b) / std::sqrt(std::clamp(o.contactStiffness, 0.01f, 100.0f));
}

static bool isWheelName(const char* name) {
    std::string n = name ? name : "";
    for (char& ch : n) ch = (char)std::tolower((unsigned char)ch);
    return n.find("wheel") != std::string::npos;
}

static mjSpec* loadRobotSpec(const std::string& path, std::string& err, std::string* warnings = nullptr,
                             std::unordered_map<std::string, float>* startPose = nullptr) {
    bool isU = urdf::isUrdf(path) || urdf::isXacro(path);  // (xacro: expanded to URDF by urdf::prepare)
    std::string file = path, warn;
    if (isU) {
        file = urdf::prepare(path, warn, err);
        if (file.empty()) return nullptr;
    }
    char e[1024] = "";
    mjSpec* s = mj_parseXML(file.c_str(), nullptr, e, sizeof(e));
    if (!s) {
        err = e;
        return nullptr;
    }
    if (!isU) {
        if (int n = excludeTouchingAtRest(s))
            warn += std::to_string(n) + " pair(s) of parts that touch at rest set not to collide with each other. ";
        if (warnings) *warnings = warn;
        return s;
    }

    // wheeled robots (a root link named like ROS's base_footprint, or wheel joints) move freely: URDF cannot say a
    // robot is not bolted down, and a fixed base would make the floor fight its wheels
    bool wheeled = false;
    for (mjsElement* je = mjs_firstElement(s, mjOBJ_JOINT); je; je = mjs_nextElement(s, je))
        if (mjs_asJoint(je)->type == mjJNT_HINGE && isWheelName(mjs_getString(mjs_getName(je)))) wheeled = true;
    mjsBody* world = mjs_findBody(s, "world");
    mjsElement* rootEl = world ? mjs_firstChild(world, mjOBJ_BODY, 0) : nullptr;
    if (rootEl) {
        std::string rn = mjs_getString(mjs_getName(rootEl));
        for (char& ch : rn) ch = (char)std::tolower((unsigned char)ch);
        if (rn.find("footprint") != std::string::npos) wheeled = true;
        bool hasJoint = mjs_firstChild(mjs_asBody(rootEl), mjOBJ_JOINT, 0) != nullptr;
        if (wheeled && !hasJoint) {
            mjsJoint* fj = mjs_addJoint(mjs_asBody(rootEl), nullptr);
            fj->type = mjJNT_FREE;
            warn += "Wheeled robot: its base moves freely, its wheels get speed motors. ";
        }
    }

    // visual geoms: no mass; a body that has visuals hides its colliding geoms
    for (mjsElement* be = mjs_firstElement(s, mjOBJ_BODY); be; be = mjs_nextElement(s, be)) {
        mjsBody* b = mjs_asBody(be);
        bool hasVisual = false;
        for (mjsElement* ge = mjs_firstChild(b, mjOBJ_GEOM, 0); ge; ge = mjs_nextChild(b, ge, 0)) {
            mjsGeom* g = mjs_asGeom(ge);
            if (g->contype == 0 && g->conaffinity == 0) {
                hasVisual = true;
                g->density = 0.0;
                g->mass = 0.0;
            }
        }
        if (hasVisual)
            for (mjsElement* ge = mjs_firstChild(b, mjOBJ_GEOM, 0); ge; ge = mjs_nextChild(b, ge, 0)) {
                mjsGeom* g = mjs_asGeom(ge);
                if (g->contype != 0 || g->conaffinity != 0) g->group = 3;
            }
    }
    // URDF links never collide with the link they hang from (MuJoCo only skips that when the parent moves: a base
    // welded to the world would grind against the first joint's link)
    for (mjsElement* be = mjs_firstElement(s, mjOBJ_BODY); be; be = mjs_nextElement(s, be)) {
        mjsBody* parent = mjs_getParent(be);
        mjString* pn = parent ? mjs_getName(parent->element) : nullptr;
        mjString* bn = mjs_getName(be);
        if (!pn || !bn || !mjs_getString(pn)[0] || !mjs_getString(bn)[0] || strcmp(mjs_getString(pn), "world") == 0) continue;
        mjsExclude* ex = mjs_addExclude(s);
        mjs_setString(ex->bodyname1, mjs_getString(pn));
        mjs_setString(ex->bodyname2, mjs_getString(bn));
    }
    mjSpec* c = mj_copySpec(s);
    mjModel* m = c ? mj_compile(c, nullptr) : nullptr;
    if (!m) {
        err = c ? mjs_getError(c) : "cannot copy the robot";
        if (c) mj_deleteSpec(c);
        mj_deleteSpec(s);
        return nullptr;
    }
    // masses and inertias as compiled
    int guessed = 0;
    for (mjsElement* be = mjs_firstElement(s, mjOBJ_BODY); be; be = mjs_nextElement(s, be)) {
        mjsBody* b = mjs_asBody(be);
        mjString* nm = mjs_getName(be);
        int id = nm ? mj_name2id(m, mjOBJ_BODY, mjs_getString(nm)) : -1;
        if (id <= 0) continue;
        if (!b->explicitinertial) guessed++;
        b->mass = m->body_mass[id];
        for (int k = 0; k < 3; k++) b->ipos[k] = m->body_ipos[3 * id + k], b->inertia[k] = m->body_inertia[3 * id + k];
        for (int k = 0; k < 4; k++) b->iquat[k] = m->body_iquat[4 * id + k];
        for (int k = 0; k < 6; k++) b->fullinertia[k] = std::numeric_limits<double>::quiet_NaN();  // (unset: use inertia + iquat)
        b->explicitinertial = 1;
    }
    if (guessed) warn += std::to_string(guessed) + " part(s) had no mass in the file: estimated from their shapes (as solid water density). ";
    // starting pose: a joint whose zero is on (or outside) the edge of its range starts mid-range (URDF arms such as
    // the Braccio are drawn upright at the middle of their servo ranges)
    int centred = 0;
    if (startPose)
        for (int j = 0; j < m->njnt; j++) {
            int t = m->jnt_type[j];
            const char* jn = mj_id2name(m, mjOBJ_JOINT, j);
            if ((t != mjJNT_HINGE && t != mjJNT_SLIDE) || !jn || !m->jnt_limited[j]) continue;
            double lo = m->jnt_range[2 * j], hi = m->jnt_range[2 * j + 1], q0 = m->qpos0[m->jnt_qposadr[j]];
            if (q0 > lo + 1e-6 && q0 < hi - 1e-6) continue;
            (*startPose)[jn] = (float)(0.5 * (lo + hi));
            centred++;
        }
    if (centred) warn += std::to_string(centred) + " joint(s) start mid-range (their zero is at a limit). ";
    // URDF <mimic>: the joint follows another (q = offset + multiplier * q_other), as a joint equality; it gets no
    // motor of its own (two-finger grippers close together from one command)
    std::unordered_map<std::string, bool> mimicking;
    std::unordered_map<std::string, JointLimitUrdf> limits;
    {
        std::ifstream in(file);
        std::stringstream ss;
        ss << in.rdbuf();
        std::string txt = ss.str();
        auto attr = [](const std::string& tag, const char* name) {
            std::string key = std::string(name) + "=\"";
            size_t p = tag.find(key);
            if (p == std::string::npos) return std::string();
            p += key.size();
            size_t q = tag.find('"', p);
            return q == std::string::npos ? std::string() : tag.substr(p, q - p);
        };
        for (size_t p = txt.find("<joint"); p != std::string::npos; p = txt.find("<joint", p + 6)) {
            size_t headEnd = txt.find('>', p);
            if (headEnd == std::string::npos) break;
            if (txt[headEnd - 1] == '/') continue;  // (<joint .../> has no children)
            size_t end = txt.find("</joint>", headEnd);
            if (end == std::string::npos) break;
            std::string head = txt.substr(p, headEnd - p), body = txt.substr(headEnd, end - headEnd);
            if (size_t lp = body.find("<limit"); lp != std::string::npos) {
                std::string lim = body.substr(lp, body.find('>', lp) - lp), jn = attr(head, "name");
                std::string ef = attr(lim, "effort"), ve = attr(lim, "velocity");
                if (!jn.empty()) limits[jn] = {ef.empty() ? 0.0f : (float)atof(ef.c_str()), ve.empty() ? 0.0f : (float)atof(ve.c_str())};
            }
            size_t mp = body.find("<mimic");
            if (mp == std::string::npos) continue;
            std::string mimic = body.substr(mp, body.find('>', mp) - mp);
            std::string name = attr(head, "name"), other = attr(mimic, "joint");
            if (name.empty() || other.empty() || mj_name2id(m, mjOBJ_JOINT, name.c_str()) < 0 ||
                mj_name2id(m, mjOBJ_JOINT, other.c_str()) < 0)
                continue;
            std::string mul = attr(mimic, "multiplier"), off = attr(mimic, "offset");
            mjsEquality* eq = mjs_addEquality(s, nullptr);
            eq->type = mjEQ_JOINT;
            mjs_setString(eq->name1, name.c_str());
            mjs_setString(eq->name2, other.c_str());
            for (int k = 0; k < 11; k++) eq->data[k] = 0.0;
            eq->data[0] = off.empty() ? 0.0 : atof(off.c_str());
            eq->data[1] = mul.empty() ? 1.0 : atof(mul.c_str());
            eq->solref[0] = 0.005;  // (stiff: the fingers stay together under grip forces)
            eq->solref[1] = 1.0;
            eq->solimp[0] = 0.95;
            eq->solimp[1] = 0.99;
            mimicking[name] = true;
        }
        if (!mimicking.empty()) warn += std::to_string(mimicking.size()) + " mimic joint(s) coupled. ";
        std::lock_guard<std::mutex> lk(g_limitsLock);
        g_urdfLimits[path] = limits;
    }
    // motors: position servos, as stiff as the load needs. Each one is the stiffest of: an 8 Hz response for its own
    // inertia; holding its part of the arm plus a 0.3 kg payload within ~1 degree (2 mm on a slide); and, on the last
    // joint of a chain (a gripper finger), squeezing with ~15 N. Rotor inertia (armature) is added where a stiff
    // servo on a light part would be numerically unstable (kept under 0.3 rad per step at 250 Hz).
    if (m->nu == 0) {
        int added = 0;
        mjData* dk = mj_makeData(m);
        mj_kinematics(m, dk);
        mj_comPos(m, dk);
        auto descendant = [&](int b, int of) {  // body b is in the subtree of body `of`
            for (; b > 0; b = m->body_parentid[b])
                if (b == of) return true;
            return false;
        };
        for (int j = 0; j < m->njnt; j++) {
            int t = m->jnt_type[j];
            const char* jn = mj_id2name(m, mjOBJ_JOINT, j);
            if ((t != mjJNT_HINGE && t != mjJNT_SLIDE) || !jn || mimicking.count(jn)) continue;
            int body = m->jnt_bodyid[j];
            const mjtNum* ax = dk->xaxis + 3 * j;
            const mjtNum* an = dk->xanchor + 3 * j;
            auto lever = [&](const mjtNum* p) {  // distance from the joint axis
                mjtNum d[3] = {p[0] - an[0], p[1] - an[1], p[2] - an[2]};
                mjtNum along = d[0] * ax[0] + d[1] * ax[1] + d[2] * ax[2];
                mjtNum r[3] = {d[0] - along * ax[0], d[1] - along * ax[1], d[2] - along * ax[2]};
                return std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
            };
            double rCom = std::max(lever(dk->subtree_com + 3 * body), 0.02), rFar = 0.02;
            bool leaf = true;
            for (int b = 1; b < m->nbody; b++)
                if (descendant(b, body)) {
                    rFar = std::max(rFar, (double)lever(dk->xpos + 3 * b));
                    for (int g = m->body_geomadr[b]; g >= 0 && g < m->body_geomadr[b] + m->body_geomnum[b]; g++)
                        rFar = std::max(rFar, (double)lever(dk->geom_xpos + 3 * g));
                }
            for (int j2 = 0; j2 < m->njnt; j2++)
                if (j2 != j && (m->jnt_type[j2] == mjJNT_HINGE || m->jnt_type[j2] == mjJNT_SLIDE) && descendant(m->jnt_bodyid[j2], body) &&
                    !mimicking.count(mj_id2name(m, mjOBJ_JOINT, j2) ? mj_id2name(m, mjOBJ_JOINT, j2) : ""))
                    leaf = false;
            const double g = 9.81, payload = 0.3, grip = 15.0;
            double mass = m->body_subtreemass[body];
            double I = std::max(m->dof_M0[m->jnt_dofadr[j]], 1e-5);
            double w = 2.0 * 3.14159265358979 * 8.0;
            double kp = I * w * w;
            if (t == mjJNT_HINGE) {
                kp = std::max(kp, (mass * rCom + payload * rFar) * g / 0.02);
                if (leaf) kp = std::max(kp, grip * rFar / 0.05);
            } else {
                kp = std::max(kp, (mass + payload) * g / 0.002);
                if (leaf) kp = std::max(kp, grip / 0.002);
            }
            static const bool oldServos = std::getenv("BRT_OLD_SERVOS") != nullptr;  // (A/B tests: inertia-only servos)
            if (oldServos) kp = I * w * w;
            if (wheeled && t == mjJNT_HINGE && isWheelName(jn)) {  // a wheel: a speed motor (rad/s), not a position servo
                double kvw = std::max(0.05, 0.3 * m->body_subtreemass[0]);
                mjsActuator* a = mjs_addActuator(s, nullptr);
                mjs_setName(a->element, jn);
                a->trntype = mjTRN_JOINT;
                mjs_setString(a->target, jn);
                a->gaintype = mjGAIN_FIXED;
                a->gainprm[0] = kvw;
                a->biastype = mjBIAS_AFFINE;
                a->biasprm[0] = a->biasprm[1] = 0.0;
                a->biasprm[2] = -kvw;
                a->ctrllimited = mjLIMITED_TRUE;
                double vmax = 10.0;
                if (auto lim = limits.find(jn); lim != limits.end() && lim->second.velocity > 0.0f) vmax = lim->second.velocity;
                a->ctrlrange[0] = -vmax, a->ctrlrange[1] = vmax;
                if (auto lim = limits.find(jn); g_useUrdfLimits && lim != limits.end() && lim->second.effort > 0.0f) {
                    a->forcelimited = mjLIMITED_TRUE;
                    a->forcerange[0] = -lim->second.effort, a->forcerange[1] = lim->second.effort;
                }
                added++;
                continue;
            }
            double dtRef = 0.004, armature = oldServos ? 0.0 : std::max(0.0, kp * (dtRef / 0.3) * (dtRef / 0.3) - I);
            if (armature > 0.0)
                if (mjsJoint* js = mjs_asJoint(mjs_findElement(s, mjOBJ_JOINT, jn))) js->armature = std::max(js->armature, armature);
            double kv = 2.0 * std::sqrt(kp * (I + armature));
            mjsActuator* a = mjs_addActuator(s, nullptr);
            mjs_setName(a->element, jn);
            if (auto lim = limits.find(jn); g_useUrdfLimits && lim != limits.end() && lim->second.effort > 0.0f) {
                a->forcelimited = mjLIMITED_TRUE;  // (the URDF's effort: the most this joint's motor can give)
                a->forcerange[0] = -lim->second.effort;
                a->forcerange[1] = lim->second.effort;
            }
            a->trntype = mjTRN_JOINT;
            mjs_setString(a->target, jn);
            a->gaintype = mjGAIN_FIXED;
            a->gainprm[0] = kp;
            a->biastype = mjBIAS_AFFINE;
            a->biasprm[0] = 0.0;
            a->biasprm[1] = -kp;
            a->biasprm[2] = -kv;
            if (m->jnt_limited[j]) {
                a->ctrllimited = mjLIMITED_TRUE;
                a->ctrlrange[0] = m->jnt_range[2 * j];
                a->ctrlrange[1] = m->jnt_range[2 * j + 1];
            }
            added++;
        }
        mj_deleteData(dk);
        if (added) warn += std::to_string(added) + " motor(s) added (the file has none). ";
    }
    mj_deleteModel(m);
    mj_deleteSpec(c);
    if (int n = excludeTouchingAtRest(s))
        warn += std::to_string(n) + " pair(s) of parts that touch at rest set not to collide with each other. ";
    if (warnings) *warnings = warn;
    return s;
}

// Result of a background model compile.
struct CompileResult {
    std::vector<std::string> robotErrors;
    mjModel* m = nullptr;
    mjData* d = nullptr;  // made (and reset) on the worker as well: allocating it is not free
    std::string error;    // nothing could be compiled
    std::string failure;  // the scene pieces were dropped
    float ms = 0.0f;
    bool withPieces = false;
    size_t pieceCount = 0;
};

struct PhysicsWorld::Impl {
    mjModel* m = nullptr;
    mjData* d = nullptr;
    struct Map {
        BodyType type;
        int body = -1, geom = -1, qpos = -1, qvel = -1, mocap = -1;
        bool hinge = false;  // gear on a fixed axle (one hinge dof instead of a free joint)
        int act = -1;        // gear motor
    };
    std::vector<uint32_t> gearMotors;  // objects with a motor actuator
    std::unordered_map<uint32_t, Map> byId;
    std::vector<uint32_t> geomObject;  // geom id -> object id (0 = not ours)
    int groundGeom = -1;
    int sceneGeomBegin = 0, sceneGeomEnd = 0;  // [begin, end) geom ids of the static scene pieces
    int walkerBody = -1, walkerGeom = -1, wq = -1, wv = -1;
    glm::vec3 walkerCenter0{0.0f};
    uint64_t structKey = 0;
    // background compile
    std::future<CompileResult> job;
    std::future<void> stepJob;  // beginUpdate
    // physics thread
    std::thread thread;
    std::atomic<bool> threadRun{false};
    std::mutex frameLock;
    // recording: full integration states with their times
    std::deque<std::vector<mjtNum>> rec;
    std::deque<double> recTime;
    // the controllers' memory at each recorded frame (policy, servo model, noise): a replay continues exactly
    struct CtrlRt {
        std::vector<float> polLast, polTarget;
        int polCount = 0;
        double polTime = -1.0, servoTime = -1.0;
        std::vector<double> servoCmd, servoGoal;
        std::vector<std::deque<std::pair<double, double>>> servoQueue;
        std::deque<std::pair<double, std::vector<float>>> polHist;
    };
    struct CtrlSnap {
        std::vector<CtrlRt> robots;
        std::string rng;
    };
    std::deque<CtrlSnap> recCtrl;
    size_t recBytes = 0;
    uint64_t recGen = ~0ull;
    double recNext = 0.0;
    std::mt19937 rng{12345};  // sensor noise (reseeded by Play: runs repeat exactly)
    bool jobFresh = false;
    uint64_t jobKey = 0;
    glm::vec3 jobSpawn{0.0f};
    std::vector<RobotJob> jobRobots;
    bool again = false, againFresh = false;
    // robots in the current model
    using RobotJob = ::RobotJob;
    struct RobotRt {
        RobotInfo info;
        std::vector<int> roots;            // top bodies of the robot
        std::vector<glm::mat4> rootLocal;  // their pose relative to the placement frame
        std::vector<int> rootFree;         // qpos address of a root free joint (-1: fixed base)
        std::vector<int> jointIds;         // model joint id of info.joints[k]
        std::vector<float> defaultQ;       // file's starting value of info.joints[k] (first coordinate)
        std::vector<float> holdTarget;     // position servos without a command hold the starting pose
        std::vector<double> servoCmd;      // position servos: the command as it ramps toward the target (servoSpeed)
        std::vector<double> servoGoal;     // the command after delay and deadband
        std::vector<std::deque<std::pair<double, double>>> servoQueue;  // (time, command) waiting out the delay
        std::vector<std::array<double, 3>> origForce;  // the model's own force limit (limited, lo, hi) per actuator
        std::deque<std::pair<double, std::vector<float>>> polHist;     // policy observations waiting out the sensor delay
        double servoTime = -1.0;           // sim time of the last ramp step (a reset starts it over)
        // trained policy driving the robot (RobotDesc::policy)
        bool polBound = false;
        std::string polPath, polError;
        std::shared_ptr<const policy::Policy> pol;  // null: none, or it does not fit this robot
        int polFreeQ = -1, polFreeD = -1;          // root free joint (-1: a fixed base)
        int polBase = -1;                          // the base body (model id)
        std::vector<int> polQ, polD, polAct;       // per action: its joint's qpos / dof address, model actuator
        std::vector<int> polKind;                  // per action: the actuator is 0 a motor, 1 a position servo, 2 a speed servo
        std::vector<int> polGroup;                 // per action: its group in the policy
        std::vector<int> polObsQ, polObsD;         // joint_pos / joint_vel joints: qpos / dof address
        std::vector<int> polBody;                  // per observation term: body (body_position), else -1
        std::vector<std::pair<int, float>> polIdle;  // motors no group drives: (actuator, control)
        std::vector<float> polLast, polTarget, polObs, polOut;
        int polCount = 0;
        double polTime = -1.0;
        PolicyProbe probe;
    };
    std::unordered_map<std::string, std::shared_ptr<const policy::Policy>> policyCache;
    std::unordered_map<std::string, std::string> policyErrors;
    std::vector<RobotRt> robots;
    std::vector<uint32_t> geomRobot;  // geom id -> robot id (0 = none)
    // every geom's contact values as compiled (robot collision settings scale these): friction, solref[0],
    // solimp width, contype, conaffinity
    std::vector<float> geomFric0, geomTc0, geomWidth0;
    std::vector<int> geomType0, geomAff0;

    void release() {
        if (d) mj_deleteData(d);
        if (m) mj_deleteModel(m);
        d = nullptr;
        m = nullptr;
    }
};

PhysicsWorld::PhysicsWorld() : impl_(new Impl) {}
PhysicsWorld::~PhysicsWorld() {
    stopThread();
    if (impl_->job.valid()) {
        CompileResult r = impl_->job.get();
        if (r.d) mj_deleteData(r.d);
        if (r.m) mj_deleteModel(r.m);
    }
    impl_->release();
    delete impl_;
}

std::string PhysicsWorld::backendName() const { return std::string("MuJoCo ") + mj_versionString(); }

// ------------------------------------------------------------------ objects
uint32_t PhysicsWorld::add(ShapeType shape, const glm::vec3& position) {
    PhysicsObject o;
    o.id = nextId_++;
    o.shape = shape;
    o.position = position;
    switch (shape) {
        case ShapeType::Box: o.size = glm::vec3(0.25f); break;
        case ShapeType::Sphere: o.size = glm::vec3(0.25f); break;
        case ShapeType::Capsule: o.size = glm::vec3(0.15f, 0.15f, 0.3f); break;
        case ShapeType::Cylinder: o.size = glm::vec3(0.25f, 0.25f, 0.25f); break;
        case ShapeType::Gear: break;
    }
    // Pleasant distinct colours (golden-ratio hue walk).
    float h = std::fmod(0.07f + 0.618034f * (float)o.id, 1.0f);
    auto ch = [&](float n) {
        float k = std::fmod(n + h * 6.0f, 6.0f);
        return 0.85f - 0.65f * std::max(0.0f, std::min(std::min(k, 4.0f - k), 1.0f));
    };
    o.color = glm::vec3(ch(5.0f), ch(3.0f), ch(1.0f));
    o.name = fmt("%s.%03u", shapeName(shape), o.id);
    if (shape == ShapeType::Gear) {
        // A 0.5 m aluminium-like gear: metal look, lubricated teeth, spinning on a fixed axle.
        o.gear.module = 0.025f;
        o.gear.thickness = 0.08f;
        o.gear.bore = 0.03f;
        gearClamp(o.gear);
        float r = gearPitchRadius(o.gear);
        o.mass = std::max(0.05f, 2700.0f * kTwoPi * 0.5f * (r * r - o.gear.bore * o.gear.bore) * o.gear.thickness);
        o.friction = 0.15f;
        o.bounciness = 0.0f;
        o.damping = 0.002f;
        o.color = glm::vec3(0.78f, 0.74f, 0.66f);
        o.metallic = 1.0f;
        o.roughness = 0.32f;
        o.size = glm::vec3(gearOuterRadius(o.gear), gearOuterRadius(o.gear), 0.5f * o.gear.thickness);
    }
    objects_.push_back(o);
    indexDirty_ = true;
    dirty_ = true;
    return o.id;
}

// ------------------------------------------------------------------ gears
uint32_t PhysicsWorld::addMeshingGear(uint32_t id, int teeth, float angle) {
    const PhysicsObject* pp = lookup(id);
    if (!pp || pp->shape != ShapeType::Gear) return 0;
    PhysicsObject parent = *pp;  // (add() may move the object array)
    uint32_t nid = add(ShapeType::Gear, parent.position);
    PhysicsObject* o = find(nid);
    GearParams g = parent.gear;
    g.teeth = teeth;
    g.motor = GearMotor::Off;
    g.meshWith = id;
    gearClamp(g);
    o->gear = g;
    float ratio = (float)g.teeth / (float)std::max(parent.gear.teeth, 1);
    o->mass = std::max(0.05f, parent.mass * ratio * ratio);
    o->type = parent.type;
    o->friction = parent.friction;
    o->damping = parent.damping;
    o->metallic = parent.metallic;
    o->roughness = parent.roughness;
    float d = 0.5f * g.module * (float)(parent.gear.teeth + g.teeth);
    o->position = parent.position + glm::normalize(parent.rotation) * glm::vec3(d * std::cos(angle), d * std::sin(angle), 0.0f);
    solveGearMeshes();
    dirty_ = true;
    return nid;
}

// Gears placed in mesh keep the centre distance m (z1 + z2) / 2 to their partner, in its plane, and are turned so
// a tooth gap faces the partner's tooth: looking along the line of centres, the tooth phases add up to half a
// pitch (rolling keeps that sum constant).
void PhysicsWorld::solveGearMeshes() {
    for (int pass = 0; pass < 4; pass++) {
        bool moved = false;
        for (PhysicsObject& o : objects_) {
            if (o.shape != ShapeType::Gear || !o.gear.meshWith) continue;
            const PhysicsObject* pp = lookup(o.gear.meshWith);
            if (!pp || pp->shape != ShapeType::Gear || pp->id == o.id) {
                o.gear.meshWith = 0;
                continue;
            }
            const PhysicsObject& P = *pp;
            o.gear.module = P.gear.module;
            gearClamp(o.gear);
            glm::quat qP = glm::normalize(P.rotation);
            glm::vec3 local = glm::inverse(qP) * (o.position - P.position);
            float beta = (std::fabs(local.x) + std::fabs(local.y) > 1e-6f) ? std::atan2(local.y, local.x) : 0.0f;
            float d = 0.5f * o.gear.module * (float)(P.gear.teeth + o.gear.teeth);
            glm::vec3 pos = P.position + qP * glm::vec3(d * std::cos(beta), d * std::sin(beta), 0.0f);
            float u = beta * (float)P.gear.teeth / kTwoPi;
            u -= std::floor(u);
            float psi = beta + 0.5f * kTwoPi - (0.5f - u) * kTwoPi / (float)o.gear.teeth;
            glm::quat rot = glm::normalize(qP * glm::angleAxis(psi, glm::vec3(0, 0, 1)));
            if (glm::length(pos - o.position) > 1e-6f || std::fabs(glm::dot(rot, glm::normalize(o.rotation))) < 1.0f - 1e-9f) {
                o.position = pos;
                o.rotation = rot;
                moved = true;
            }
        }
        if (!moved) break;
    }
}

float PhysicsWorld::gearRpm(uint32_t id) const {
    const Impl& I = *impl_;
    if (!simulating() || !I.d) return 0.0f;
    auto it = I.byId.find(id);
    if (it == I.byId.end() || it->second.qvel < 0) return 0.0f;
    const Impl::Map& mp = it->second;
    double w = mp.hinge ? I.d->qvel[mp.qvel] : I.d->qvel[mp.qvel + 5];  // free joint: body-local angular velocity
    return (float)(w * 60.0 / kTwoPi);
}

float PhysicsWorld::gearTorque(uint32_t id) const {
    const Impl& I = *impl_;
    if (!simulating() || !I.d) return 0.0f;
    auto it = I.byId.find(id);
    if (it == I.byId.end() || it->second.act < 0) return 0.0f;
    return (float)I.d->actuator_force[it->second.act];
}

uint32_t PhysicsWorld::duplicate(uint32_t id) {
    PhysicsObject* src = find(id);
    if (!src) return 0;
    PhysicsObject o = *src;
    o.id = nextId_++;
    o.name = fmt("%s.%03u", shapeName(o.shape), o.id);
    o.gear.meshWith = 0;
    glm::vec3 p;
    glm::quat r;
    if (pose(id, p, r)) {
        o.position = p;
        o.rotation = r;
    }
    o.position.z += 2.0f * std::max(o.size.x, std::max(o.size.y, o.size.z)) + 0.05f;
    objects_.push_back(o);
    indexDirty_ = true;
    dirty_ = true;
    return o.id;
}

uint32_t PhysicsWorld::addObject(PhysicsObject o) {
    o.id = nextId_++;
    o.gear.meshWith = 0;
    for (const PhysicsObject& x : objects_)  // a copy whose name is taken: "Box.007" style, numbered by its id
        if (x.name == o.name) {
            std::string base = o.name;
            size_t dot = base.find_last_of('.');
            if (dot != std::string::npos && dot + 1 < base.size() && base.find_first_not_of("0123456789", dot + 1) == std::string::npos)
                base.resize(dot);
            o.name = fmt("%s.%03u", base.c_str(), o.id);
            break;
        }
    objects_.push_back(o);
    indexDirty_ = true;
    dirty_ = true;
    return o.id;
}

void PhysicsWorld::editorState(std::vector<PhysicsObject>& objects, std::vector<RobotDesc>& robots) const {
    objects = objects_;
    robots.clear();
    for (const RobotDesc& r : robots_)
        if (!r.transient) robots.push_back(r);
}

void PhysicsWorld::restoreEditorState(const std::vector<PhysicsObject>& objects, const std::vector<RobotDesc>& robots) {
    endGrab();
    objects_ = objects;
    for (const PhysicsObject& o : objects_) nextId_ = std::max(nextId_, o.id + 1);
    std::vector<RobotDesc> keep;
    for (const RobotDesc& r : robots_)
        if (r.transient) keep.push_back(r);
    robots_ = robots;
    robots_.insert(robots_.end(), keep.begin(), keep.end());
    for (const RobotDesc& r : robots_) nextRobotId_ = std::max(nextRobotId_, r.id + 1);
    indexDirty_ = true;
    dirty_ = true;
    if (!simulating()) prepareGears();
}

void PhysicsWorld::remove(uint32_t id) {
    if (grabId_ == id) endGrab();
    objects_.erase(std::remove_if(objects_.begin(), objects_.end(), [&](auto& o) { return o.id == id; }), objects_.end());
    indexDirty_ = true;
    dirty_ = true;
}

void PhysicsWorld::clear() {
    endGrab();
    objects_.clear();
    indexDirty_ = true;
    dirty_ = true;
}

const PhysicsObject* PhysicsWorld::lookup(uint32_t id) const {
    if (indexDirty_ || index_.size() != objects_.size()) {
        index_.clear();
        for (size_t i = 0; i < objects_.size(); i++) index_[objects_[i].id] = i;
        indexDirty_ = false;
    }
    auto it = index_.find(id);
    return it == index_.end() ? nullptr : &objects_[it->second];
}

PhysicsObject* PhysicsWorld::find(uint32_t id) { return const_cast<PhysicsObject*>(lookup(id)); }

// ------------------------------------------------------------------ model
std::string PhysicsWorld::buildXml(bool withWalker) const {
    const PhysicsSettings& s = settings;
    std::string x;
    x += "<mujoco model=\"blender_rt\">\n";
    x += "  <compiler angle=\"radian\" autolimits=\"true\"/>\n";
    // Sleeping: bodies at rest drop out of the solver until something touches or pushes them.
    // Gears: exact constraint diagonals. The default estimate uses each body's translational weight, which is ~0 for
    // a gear spinning on a fixed axle; the contact regularisation then vanishes and the Newton solve blows up.
    bool gears = std::any_of(objects_.begin(), objects_.end(), [](const PhysicsObject& o) { return o.shape == ShapeType::Gear; });
    std::string flags;
    if (s.sleep) flags += " sleep=\"enable\"";
    if (gears) flags += " diagexact=\"enable\"";
    x += fmt("  <option timestep=\"%.9g\" gravity=\"%.9g %.9g %.9g\" iterations=\"%d\" integrator=\"implicitfast\" cone=\"elliptic\">%s</option>\n",
             std::clamp(s.timestep, 0.0005f, 0.02f), s.gravity.x, s.gravity.y, s.gravity.z, std::clamp(s.iterations, 1, 1000),
             flags.empty() ? "" : ("<flag" + flags + "/>").c_str());
    x += "  <size memory=\"64M\"/>\n";
    x += "  <default><geom condim=\"3\" solimp=\"0.95 0.99 0.001 0.5 2\"/></default>\n";
    size_t assetPos = x.size();
    std::string assets, actuators;
    x += "  <worldbody>\n";
    if (s.ground)
        x += fmt("    <geom name=\"ground\" type=\"plane\" size=\"0 0 1\" pos=\"0 0 %.9g\" friction=\"%.9g 0.005 0.0001\" "
                 "solref=\"0.01 1\" solmix=\"0.001\" contype=\"%d\" conaffinity=\"%d\"/>\n",
                 s.groundHeight, std::max(s.groundFriction, 0.0f), (int)kAllCollisionGroups, (int)kAllCollisionGroups);
    for (const PhysicsObject& o : objects_) {
        if (o.shape == ShapeType::Gear) {
            x += gearXml(o, assets, actuators);
            continue;
        }
        std::string size;
        const char* type = "box";
        switch (o.shape) {
            case ShapeType::Box: size = fmt("%.9g %.9g %.9g", std::max(o.size.x, 1e-3f), std::max(o.size.y, 1e-3f), std::max(o.size.z, 1e-3f)); break;
            case ShapeType::Sphere: type = "sphere"; size = fmt("%.9g", std::max(o.size.x, 1e-3f)); break;
            case ShapeType::Capsule: type = "capsule"; size = fmt("%.9g %.9g", std::max(o.size.x, 1e-3f), std::max(o.size.z, 1e-3f)); break;
            case ShapeType::Cylinder: type = "cylinder"; size = fmt("%.9g %.9g", std::max(o.size.x, 1e-3f), std::max(o.size.z, 1e-3f)); break;
            case ShapeType::Gear: break;
        }
        // Bounciness -> contact damping ratio (1 = critically damped, no bounce); stiffer contacts when bouncy.
        float b = std::clamp(o.bounciness, 0.0f, 1.0f);
        std::string geom = fmt("<geom name=\"g%u\" type=\"%s\" size=\"%s\" friction=\"%.9g %.9g %.9g\" solref=\"%.9g %.9g\" condim=\"%d\"",
                               o.id, type, size.c_str(), std::max(o.friction, 0.0f), std::max(o.spinFriction, 0.0f),
                               std::max(o.rollingFriction, 0.0f), objectContactTc(o), 1.0f - 0.96f * b, objectCondim(o)) +
                           fmt(" contype=\"%d\" conaffinity=\"%d\"", objectContactBits(o), objectContactBits(o));
        glm::quat q = glm::normalize(o.rotation);
        std::string pose = fmt("pos=\"%.9g %.9g %.9g\" quat=\"%.9g %.9g %.9g %.9g\"", o.position.x, o.position.y, o.position.z,
                               q.w, q.x, q.y, q.z);
        switch (o.type) {
            case BodyType::Static: x += "    " + geom + " " + pose + "/>\n"; break;
            case BodyType::Kinematic:
                x += fmt("    <body name=\"o%u\" mocap=\"true\" %s>", o.id, pose.c_str()) + geom + "/></body>\n";
                break;
            case BodyType::Dynamic:
                x += fmt("    <body name=\"o%u\" %s><joint name=\"j%u\" type=\"free\" damping=\"%.9g\"/>", o.id, pose.c_str(), o.id,
                         std::max(o.damping, 0.0f) * std::max(o.mass, 1e-3f)) +
                     geom + fmt(" mass=\"%.9g\"/></body>\n", std::max(o.mass, 1e-3f));
                break;
        }
    }
    if (withWalker) {
        float r = std::clamp(s.walkerRadius, 0.05f, 1.0f);
        float half = std::max(s.walkerHeight * 0.5f - r, 0.01f);
        glm::vec3 c = walkerSpawn_ + glm::vec3(0.0f, 0.0f, s.walkerHeight * 0.5f + 0.02f);
        // Slide joints only: the capsule stays upright. Priority + condim 1: frictionless against everything,
        // the controller drives it with forces.
        x += fmt("    <body name=\"walker\" pos=\"%.9g %.9g %.9g\">"
                 "<joint name=\"walk_x\" type=\"slide\" axis=\"1 0 0\"/><joint name=\"walk_y\" type=\"slide\" axis=\"0 1 0\"/>"
                 "<joint name=\"walk_z\" type=\"slide\" axis=\"0 0 1\"/>"
                 "<geom name=\"walker\" type=\"capsule\" size=\"%.9g %.9g\" mass=\"%.9g\" priority=\"1\" condim=\"1\" solref=\"0.01 1\" "
                 "contype=\"%d\" conaffinity=\"%d\"/></body>\n",
                 c.x, c.y, c.z, r, half, std::max(s.walkerMass, 1.0f), (int)kAllCollisionGroups, (int)kAllCollisionGroups);
    }
    x += "  </worldbody>\n";
    if (!actuators.empty()) x += "  <actuator>\n" + actuators + "  </actuator>\n";
    x += "</mujoco>\n";
    if (!assets.empty()) x.insert(assetPos, "  <asset>\n" + assets + "  </asset>\n");
    return x;
}

// A gear: a body with the hub (a cylinder out to the root circle, geom "g<id>") and one convex mesh geom per
// tooth, all sharing one tooth mesh. Fixed axle: a hinge about the local Z axis at the editor pose.
std::string PhysicsWorld::gearXml(const PhysicsObject& o, std::string& assets, std::string& actuators) const {
    GearParams g = o.gear;
    gearClamp(g);
    float h = 0.5f * g.thickness, rf = gearRootRadius(g), r = gearPitchRadius(g);
    std::vector<glm::vec2> outline;
    gearToothOutline(g, outline);
    std::string verts;
    for (int side = -1; side <= 1; side += 2)
        for (const glm::vec2& v : outline) verts += fmt("%.9g %.9g %.9g ", v.x, v.y, side * h);
    assets += fmt("    <mesh name=\"tooth%u\" vertex=\"", o.id) + verts + "\"/>\n";  // (fmt stops at 512 characters)

    float tc = gearSolref(settings.timestep);
    std::string common = fmt("friction=\"%.9g 0.005 0.0001\" solref=\"%.9g 1\" contype=\"%d\" conaffinity=\"%d\"",
                             std::max(o.friction, 0.0f), tc, objectContactBits(o), objectContactBits(o));
    glm::quat q = glm::normalize(o.rotation);
    std::string pose = fmt("pos=\"%.9g %.9g %.9g\" quat=\"%.9g %.9g %.9g %.9g\"", o.position.x, o.position.y, o.position.z, q.w, q.x,
                           q.y, q.z);
    std::string body;
    if (o.type == BodyType::Kinematic) body = fmt("    <body name=\"o%u\" mocap=\"true\" %s>", o.id, pose.c_str());
    else body = fmt("    <body name=\"o%u\" %s>", o.id, pose.c_str());
    if (o.type == BodyType::Dynamic) {
        float M = std::max(o.mass, 1e-3f), b = g.bore;
        float izz = 0.5f * M * (r * r + b * b), ixx = M * (3.0f * (r * r + b * b) + g.thickness * g.thickness) / 12.0f;
        body += fmt("<inertial pos=\"0 0 0\" mass=\"%.9g\" diaginertia=\"%.9g %.9g %.9g\"/>", M, ixx, ixx, izz);
        float damp = std::max(o.damping, 0.0f) * M;
        if (g.axle == GearAxle::Fixed) {
            body += fmt("<joint name=\"j%u\" type=\"hinge\" axis=\"0 0 1\" damping=\"%.9g\" frictionloss=\"%.9g\"/>", o.id, damp,
                        g.axleFriction);
            if (g.motor == GearMotor::Speed)
                actuators += fmt("    <velocity name=\"m%u\" joint=\"j%u\" kv=\"%.9g\" forcerange=\"%.9g %.9g\"/>\n", o.id, o.id,
                                 gearMotorKv(g), -std::fabs(g.motorTorque), std::fabs(g.motorTorque));
            else if (g.motor == GearMotor::Torque)
                actuators += fmt("    <motor name=\"m%u\" joint=\"j%u\"/>\n", o.id, o.id);
        } else {
            body += fmt("<joint name=\"j%u\" type=\"free\" damping=\"%.9g\"/>", o.id, damp);
        }
    }
    body += fmt("<geom name=\"g%u\" type=\"cylinder\" size=\"%.9g %.9g\" %s/>", o.id, rf, h, common.c_str());
    for (int k = 0; k < g.teeth; k++) {
        float a = kTwoPi * k / g.teeth;
        // (teeth slide on each other with the gear's friction: some of the motor's work is lost, like in real gears)
        body += fmt("<geom type=\"mesh\" mesh=\"tooth%u\" quat=\"%.9g 0 0 %.9g\" %s/>", o.id, std::cos(0.5f * a), std::sin(0.5f * a),
                    common.c_str());
    }
    return body + "</body>\n";
}

std::string PhysicsWorld::modelXml() const { return buildXml(walkerWanted_ && settings.walker && simulating()); }

// ---- background compilation
// mj_compile of a big scene (thousands of collision pieces) takes a few hundred ms: it runs on a worker thread
// while the current model keeps simulating; the new model is swapped in (carrying the motion over) when ready.

static CompileResult compileModel(std::string xml, std::shared_ptr<const std::vector<std::vector<glm::vec3>>> pieces,
                                  float friction, std::vector<RobotJob> robots) {
    CompileResult r;
    auto t0 = std::chrono::high_resolution_clock::now();
    bool withPieces = pieces && !pieces->empty();
    for (int attempt = 0; attempt < 2 && !r.m; attempt++) {
        char err[1024] = "";
        mjSpec* spec = mj_parseXMLString(xml.c_str(), nullptr, err, sizeof(err));
        if (!spec) {
            r.error = std::string("Physics model: ") + err;
            return r;
        }
        // Static scene pieces: added through the spec API (far too much data for XML text).
        if (withPieces) {
            mjsBody* world = mjs_findBody(spec, "world");
            char nm[32];
            std::vector<float> v;
            for (size_t i = 0; i < pieces->size(); i++) {
                v.clear();
                for (const glm::vec3& p : (*pieces)[i]) v.insert(v.end(), {p.x, p.y, p.z});
                mjsMesh* mesh = mjs_addMesh(spec, nullptr);
                snprintf(nm, sizeof(nm), "scene%zu", i);
                mjs_setName(mesh->element, nm);
                mjs_setFloat(mesh->uservert, v.data(), (int)v.size());
                mesh->maxhullvert = 64;
                mesh->inertia = mjMESH_INERTIA_SHELL;
                mjsGeom* g = mjs_addGeom(world, nullptr);
                g->type = mjGEOM_MESH;
                mjs_setString(g->meshname, nm);
                g->friction[0] = std::max(friction, 0.0f);
                g->solref[0] = 0.01;
                g->solref[1] = 1.0;
                g->solmix = 0.001;
            }
        }
        // Robots: each file's top bodies are attached under a frame at the robot's placement, names prefixed "r<id>/"
        // (their meshes, materials, actuators and sensors come along).
        std::vector<mjSpec*> children;
        r.robotErrors.clear();
        for (const RobotJob& rb : robots) {
            std::string e2;
            mjSpec* c = loadRobotSpec(rb.path, e2);
            if (!c) {
                r.robotErrors.push_back(rb.path + ": " + e2);
                continue;
            }
            children.push_back(c);
            if (rb.grip && gripContacts(c)) {  // (an arm: grasp-friendly solver options for the whole scene)
                spec->option.impratio = std::max(spec->option.impratio, 10.0);
                spec->option.noslip_iterations = std::max(spec->option.noslip_iterations, rb.noslip);
            }
            mjsBody* world = mjs_findBody(spec, "world");
            mjsFrame* f = mjs_addFrame(world, nullptr);
            f->pos[0] = rb.pos.x, f->pos[1] = rb.pos.y, f->pos[2] = rb.pos.z;
            f->quat[0] = std::cos(rb.yaw * 0.5f), f->quat[1] = 0.0, f->quat[2] = 0.0, f->quat[3] = std::sin(rb.yaw * 0.5f);
            mjsBody* cw = mjs_findBody(c, "world");
            std::vector<mjsElement*> tops;
            for (mjsElement* e = mjs_firstChild(cw, mjOBJ_BODY, 0); e; e = mjs_nextChild(cw, e, 0)) tops.push_back(e);
            std::string prefix = "r" + std::to_string(rb.id) + "/";
            int k = 0;
            for (mjsElement* e : tops) {
                mjsElement* a = mjs_attach(f->element, e, prefix.c_str(), "");
                if (!a) {
                    r.robotErrors.push_back(rb.path + ": " + mjs_getError(spec));
                    continue;
                }
                mjString* nm = mjs_getName(a);
                const char* s = nm ? mjs_getString(nm) : nullptr;
                if (!s || !s[0]) mjs_setName(a, (prefix + "root" + std::to_string(k)).c_str());
                k++;
            }
        }
        r.m = mj_compile(spec, nullptr);
        for (mjSpec* c : children) mj_deleteSpec(c);
        if (!r.m) {
            r.failure = mjs_getError(spec);
            fprintf(stderr, "Physics compile: %s\n", r.failure.c_str());
            withPieces = false;  // retry without the scene geometry
        }
        mj_deleteSpec(spec);
    }
    if (!r.m) r.error = "Physics compile: " + r.failure;
    else {
        r.d = mj_makeData(r.m);
        mj_resetData(r.m, r.d);
    }
    r.withPieces = withPieces;
    r.pieceCount = withPieces ? pieces->size() : 0;
    r.ms = std::chrono::duration<float, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    return r;
}

void PhysicsWorld::requestCompile(bool fresh) {
    Impl& I = *impl_;
    if (I.job.valid()) {  // one at a time: compile again (with the latest edits) when this one lands
        I.again = true;
        I.againFresh |= fresh;
        return;
    }
    bool withWalker = walkerWanted_ && settings.walker && simulating();
    I.jobFresh = fresh;
    I.jobKey = structureKey(withWalker);
    I.jobSpawn = walkerSpawn_;
    auto pieces = settings.sceneCollision ? scenePieces_ : nullptr;
    urdf::setCollisionDetail(settings.collisionDetail);
    g_useUrdfLimits = settings.urdfLimits;
    I.jobRobots.clear();
    for (const RobotDesc& rd : robots_)
        I.jobRobots.push_back({rd.id, rd.path, rd.position, rd.yaw, settings.gripAssist, std::clamp(settings.noslipIterations, 0, 50)});
    I.job = std::async(std::launch::async, compileModel, buildXml(withWalker), pieces, settings.groundFriction, I.jobRobots);
}

bool PhysicsWorld::pollCompile(bool wait) {
    Impl& I = *impl_;
    if (!I.job.valid()) return false;
    if (!wait && I.job.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
    CompileResult r = I.job.get();
    if (r.m) applyModel(&r);
    else error_ = r.error;
    if (I.jobFresh) startPending_ = false;  // (even on failure: keep running the previous model)
    if (I.again) {
        bool f = I.againFresh;
        I.again = I.againFresh = false;
        requestCompile(f);
    }
    return true;
}

void PhysicsWorld::waitIdle() {
    while (pollCompile(true)) {
    }
}

bool PhysicsWorld::compiling() const { return impl_->job.valid(); }

void PhysicsWorld::applyModel(void* result) {
    CompileResult& r = *(CompileResult*)result;
    struct Timer {
        std::chrono::high_resolution_clock::time_point t = std::chrono::high_resolution_clock::now();
        ~Timer() {
            if (getenv("BRT_PHYS_DEBUG"))
                fprintf(stderr, "physics model swap: %.2f ms%c",
                        std::chrono::duration<float, std::milli>(std::chrono::high_resolution_clock::now() - t).count(), 10);
        }
    } timer;
    Impl& I = *impl_;
    bool keepState = !I.jobFresh;
    // ---- carry the motion over
    std::unordered_map<uint32_t, SavedState> saved;
    bool hadWalker = false;
    mjtNum walkerQ[3] = {0, 0, 0}, walkerV[3] = {0, 0, 0};
    double time = 0.0;
    if (keepState && I.m) {
        for (auto& [id, mp] : I.byId) {
            SavedState st{};
            glm::vec3 p;
            glm::quat q;
            if (!pose(id, p, q)) continue;
            st.pos = p;
            st.rot = q;
            st.lin = st.ang = glm::vec3(0.0f);
            if (mp.hinge) {
                st.hinge = true;
                st.hq = I.d->qpos[mp.qpos];
                st.hv = I.d->qvel[mp.qvel];
            } else if (mp.qvel >= 0) {
                st.lin = v3(I.d->qvel + mp.qvel);
                st.ang = v3(I.d->qvel + mp.qvel + 3);
            }
            saved[id] = st;
        }
        if (I.walkerBody >= 0) {
            hadWalker = true;
            for (int k = 0; k < 3; k++) {
                walkerQ[k] = I.d->qpos[I.wq + k];
                walkerV[k] = I.d->qvel[I.wv + k];
            }
        }
        time = I.d->time;
    }
    // Robot joints are carried over by name.
    std::unordered_map<std::string, std::pair<std::vector<mjtNum>, std::vector<mjtNum>>> savedJoints;
    if (keepState && I.m) {
        for (int j = 0; j < I.m->njnt; j++) {
            const char* nm = mj_id2name(I.m, mjOBJ_JOINT, j);
            if (!nm || nm[0] != 'r' || !strchr(nm, '/')) continue;
            int t = I.m->jnt_type[j], nq = t == mjJNT_FREE ? 7 : t == mjJNT_BALL ? 4 : 1, nv = t == mjJNT_FREE ? 6 : t == mjJNT_BALL ? 3 : 1;
            auto& sv = savedJoints[nm];
            sv.first.assign(I.d->qpos + I.m->jnt_qposadr[j], I.d->qpos + I.m->jnt_qposadr[j] + nq);
            sv.second.assign(I.d->qvel + I.m->jnt_dofadr[j], I.d->qvel + I.m->jnt_dofadr[j] + nv);
        }
    }
    mjModel* m = r.m;
    error_ = r.failure.empty() ? "" : "Scene collision disabled: " + r.failure;
    for (const std::string& e : r.robotErrors) error_ += (error_.empty() ? "Robot: " : "\nRobot: ") + e;
    compileMs_ = r.ms;
    // Free the old model off the main thread (large arena).
    if (I.m || I.d) {
        mjModel* om = I.m;
        mjData* od = I.d;
        std::thread([om, od]() {
            if (od) mj_deleteData(od);
            if (om) mj_deleteModel(om);
        }).detach();
        I.m = nullptr;
        I.d = nullptr;
    }
    I.m = m;
    I.d = r.d;

    // ---- name -> index maps (the body type comes from the model: objects may have changed while it compiled)
    I.byId.clear();
    I.gearMotors.clear();
    I.geomObject.assign(m->ngeom, 0);
    char name[32];
    for (const PhysicsObject& o : objects_) {
        Impl::Map mp;
        snprintf(name, sizeof(name), "g%u", o.id);
        mp.geom = mj_name2id(m, mjOBJ_GEOM, name);
        if (mp.geom < 0) continue;
        I.geomObject[mp.geom] = o.id;
        mp.body = m->geom_bodyid[mp.geom];
        snprintf(name, sizeof(name), "j%u", o.id);
        int j = mj_name2id(m, mjOBJ_JOINT, name);
        if (j >= 0) {
            mp.type = BodyType::Dynamic;
            mp.qpos = m->jnt_qposadr[j];
            mp.qvel = m->jnt_dofadr[j];
            mp.hinge = m->jnt_type[j] == mjJNT_HINGE;
        } else if (mp.body > 0 && m->body_mocapid[mp.body] >= 0) {
            mp.type = BodyType::Kinematic;
            mp.mocap = m->body_mocapid[mp.body];
        } else {
            mp.type = BodyType::Static;
        }
        if (o.shape == ShapeType::Gear) {
            if (mp.body > 0)  // the teeth belong to the gear too (picking)
                for (int gi = m->body_geomadr[mp.body]; gi < m->body_geomadr[mp.body] + m->body_geomnum[mp.body]; gi++)
                    I.geomObject[gi] = o.id;
            snprintf(name, sizeof(name), "m%u", o.id);
            mp.act = mj_name2id(m, mjOBJ_ACTUATOR, name);
            if (mp.act >= 0) I.gearMotors.push_back(o.id);
        }
        I.byId[o.id] = mp;
    }
    I.structKey = I.jobKey;
    I.groundGeom = mj_name2id(m, mjOBJ_GEOM, "ground");
    I.sceneGeomBegin = I.sceneGeomEnd = 0;
    if (int first = r.withPieces ? mj_name2id(m, mjOBJ_MESH, "scene0") : -1; first >= 0) {
        for (int gi = 0; gi < m->ngeom; gi++)
            if (m->geom_type[gi] == mjGEOM_MESH && m->geom_dataid[gi] == first) {
                I.sceneGeomBegin = gi;
                I.sceneGeomEnd = gi + (int)r.pieceCount;
                break;
            }
    }
    for (int g = I.sceneGeomBegin; g < I.sceneGeomEnd; g++)
        if (m->geom_contype[g] || m->geom_conaffinity[g]) m->geom_contype[g] = m->geom_conaffinity[g] = (int)kAllCollisionGroups;
    I.walkerBody = mj_name2id(m, mjOBJ_BODY, "walker");
    I.walkerGeom = mj_name2id(m, mjOBJ_GEOM, "walker");
    if (I.walkerBody >= 0) {
        int j = mj_name2id(m, mjOBJ_JOINT, "walk_x");
        I.wq = m->jnt_qposadr[j];
        I.wv = m->jnt_dofadr[j];
        I.walkerCenter0 = v3(m->body_pos + 3 * I.walkerBody);
    } else {
        I.wq = I.wv = -1;
    }

    // ---- initial / carried state
    for (const PhysicsObject& o : objects_) {
        auto it = I.byId.find(o.id);
        if (it == I.byId.end()) continue;
        const Impl::Map& mp = it->second;
        auto sv = saved.find(o.id);
        if (sv != saved.end()) {
            const SavedState& st = sv->second;
            if (mp.hinge) {
                if (st.hinge) {
                    I.d->qpos[mp.qpos] = st.hq;
                    I.d->qvel[mp.qvel] = st.hv;
                }
            } else if (st.hinge) {
                // (was on a fixed axle, now free: starts from its current pose, at rest)
            } else if (mp.qpos >= 0) {
                mjtNum* q = I.d->qpos + mp.qpos;
                q[0] = st.pos.x, q[1] = st.pos.y, q[2] = st.pos.z;
                q[3] = st.rot.w, q[4] = st.rot.x, q[5] = st.rot.y, q[6] = st.rot.z;
                mjtNum* v = I.d->qvel + mp.qvel;
                v[0] = st.lin.x, v[1] = st.lin.y, v[2] = st.lin.z, v[3] = st.ang.x, v[4] = st.ang.y, v[5] = st.ang.z;
            } else if (mp.mocap >= 0) {
                mjtNum* p = I.d->mocap_pos + 3 * mp.mocap;
                mjtNum* q = I.d->mocap_quat + 4 * mp.mocap;
                p[0] = st.pos.x, p[1] = st.pos.y, p[2] = st.pos.z;
                q[0] = st.rot.w, q[1] = st.rot.x, q[2] = st.rot.y, q[3] = st.rot.z;
            }
        } else if (mp.qvel >= 0 && !mp.hinge && simulating()) {
            mjtNum* v = I.d->qvel + mp.qvel;
            v[0] = o.initialVelocity.x, v[1] = o.initialVelocity.y, v[2] = o.initialVelocity.z;
        }
    }
    bool spawnApplied = I.walkerBody >= 0 && I.jobSpawn == walkerSpawn_;
    if (hadWalker && I.walkerBody >= 0 && !(walkerFresh_ && spawnApplied)) {
        for (int k = 0; k < 3; k++) {
            I.d->qpos[I.wq + k] = walkerQ[k];
            I.d->qvel[I.wv + k] = walkerV[k];
        }
    }
    if (spawnApplied) walkerFresh_ = false;
    // ---- robots
    mapRobots();
    applyRobotParams(!keepState || !simulating());
    for (auto& [nm, sv] : savedJoints) {
        int j = mj_name2id(m, mjOBJ_JOINT, nm.c_str());
        if (j < 0) continue;
        int t = m->jnt_type[j], nq = t == mjJNT_FREE ? 7 : t == mjJNT_BALL ? 4 : 1, nv = t == mjJNT_FREE ? 6 : t == mjJNT_BALL ? 3 : 1;
        if ((int)sv.first.size() != nq || (int)sv.second.size() != nv) continue;
        for (int k = 0; k < nq; k++) I.d->qpos[m->jnt_qposadr[j] + k] = sv.first[k];
        for (int k = 0; k < nv; k++) I.d->qvel[m->jnt_dofadr[j] + k] = sv.second[k];
    }
    I.d->time = time;
    mj_forward(m, I.d);
    if (grabId_ == kGrabRobot) {  // body ids may have moved: find the grabbed part again by name
        grabBody_ = grabBodyName_.empty() ? -1 : mj_name2id(m, mjOBJ_BODY, grabBodyName_.c_str());
        if (grabBody_ <= 0) grabId_ = 0;
    } else if (grabId_ && !I.byId.count(grabId_)) {
        grabId_ = 0;
    }
}

void PhysicsWorld::ensureModel() {
    pollCompile(false);
    if (!dirty_ && (impl_->m || impl_->job.valid())) return;
    dirty_ = false;
    prepareGears();
    if (patchModel()) return;
    requestCompile(!simulating());  // editing: start from the editor poses; simulating: keep the motion
}

void PhysicsWorld::prepareGears() {
    bool any = false;
    for (PhysicsObject& o : objects_) {
        if (o.shape != ShapeType::Gear) continue;
        gearClamp(o.gear);
        o.size = glm::vec3(gearOuterRadius(o.gear), gearOuterRadius(o.gear), 0.5f * o.gear.thickness);
        any = true;
    }
    if (any && !simulating()) solveGearMeshes();
}

uint64_t PhysicsWorld::structureKey(bool withWalker) const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void* p, size_t n) {
        for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t*)p)[i]) * 1099511628211ull;
    };
    mix(&withWalker, sizeof(withWalker));
    mix(&settings.ground, sizeof(bool));
    mix(&settings.sceneCollision, sizeof(bool));
    mix(&settings.sleep, sizeof(bool));
    mix(&settings.gripAssist, sizeof(bool));
    mix(&settings.noslipIterations, sizeof(int));
    mix(&settings.collisionDetail, sizeof(int));
    mix(&settings.urdfLimits, sizeof(bool));
    mix(&sceneVersion_, sizeof(sceneVersion_));
    mix(&robotFilesVersion_, sizeof(robotFilesVersion_));
    if (withWalker) {
        mix(&walkerSpawn_, 12);
        mix(&settings.walkerHeight, 4);
        mix(&settings.walkerRadius, 4);
        mix(&settings.walkerMass, 4);
    }
    for (const RobotDesc& rd : robots_) {
        mix(&rd.id, 4);
        mix(rd.path.data(), rd.path.size());
    }
    for (const PhysicsObject& o : objects_) {
        mix(&o.id, 4);
        mix(&o.shape, 4);
        mix(&o.type, 4);
        mix(&o.size, 12);
        mix(&o.collide, 1);
        if (o.shape == ShapeType::Gear) {
            const GearParams& g = o.gear;
            mix(&g.teeth, 4);
            mix(&g.module, 4);
            mix(&g.thickness, 4);
            mix(&g.pressureAngle, 4);
            mix(&g.backlash, 4);
            mix(&g.axle, 4);
            mix(&g.motor, 4);
        }
    }
    return h;
}

bool PhysicsWorld::patchModel() {
    Impl& I = *impl_;
    mjModel* m = I.m;
    mjData* d = I.d;
    bool withWalker = walkerWanted_ && settings.walker && simulating();
    if (!m || structureKey(withWalker) != I.structKey) return false;
    const PhysicsSettings& s = settings;
    m->opt.timestep = std::clamp(s.timestep, 0.0005f, 0.02f);
    m->opt.iterations = std::clamp(s.iterations, 1, 1000);
    for (int k = 0; k < 3; k++) m->opt.gravity[k] = s.gravity[k];
    if (I.groundGeom >= 0) {
        m->geom_friction[3 * I.groundGeom] = std::max(s.groundFriction, 0.0f);
        m->geom_pos[3 * I.groundGeom + 2] = s.groundHeight;
    }
    for (int g = I.sceneGeomBegin; g < I.sceneGeomEnd; g++) m->geom_friction[3 * g] = std::max(s.groundFriction, 0.0f);
    bool massChanged = false;
    for (const PhysicsObject& o : objects_) {
        auto it = I.byId.find(o.id);
        if (it == I.byId.end()) continue;
        const Impl::Map& mp = it->second;
        float b = std::clamp(o.bounciness, 0.0f, 1.0f);
        glm::quat q = glm::normalize(o.rotation);
        if (o.shape == ShapeType::Gear) {
            if (patchGear(o, &mp)) massChanged = true;
            continue;
        }
        m->geom_friction[3 * mp.geom] = std::max(o.friction, 0.0f);
        m->geom_friction[3 * mp.geom + 1] = std::max(o.spinFriction, 0.0f);
        m->geom_friction[3 * mp.geom + 2] = std::max(o.rollingFriction, 0.0f);
        m->geom_condim[mp.geom] = objectCondim(o);
        m->geom_contype[mp.geom] = m->geom_conaffinity[mp.geom] = objectContactBits(o);
        m->geom_solref[2 * mp.geom] = objectContactTc(o);
        m->geom_solref[2 * mp.geom + 1] = 1.0f - 0.96f * b;
        if (o.type == BodyType::Dynamic) {
            int body = mp.body;
            double mass = std::max(o.mass, 1e-3f);
            if (std::fabs(m->body_mass[body] - mass) > 1e-9) {
                double r = mass / m->body_mass[body];
                m->body_mass[body] = mass;
                for (int k = 0; k < 3; k++) m->body_inertia[3 * body + k] *= r;
                massChanged = true;
            }
            for (int k = 0; k < 6; k++) m->dof_damping[mp.qvel + k] = std::max(o.damping, 0.0f) * mass;
            if (!simulating()) {  // editor pose = initial state
                double qp[7] = {o.position.x, o.position.y, o.position.z, q.w, q.x, q.y, q.z};
                for (int k = 0; k < 7; k++) m->qpos0[mp.qpos + k] = d->qpos[mp.qpos + k] = qp[k];
            }
        } else if (!simulating()) {
            double p[3] = {o.position.x, o.position.y, o.position.z}, qq[4] = {q.w, q.x, q.y, q.z};
            if (o.type == BodyType::Kinematic) {
                for (int k = 0; k < 3; k++) m->body_pos[3 * mp.body + k] = d->mocap_pos[3 * mp.mocap + k] = p[k];
                for (int k = 0; k < 4; k++) m->body_quat[4 * mp.body + k] = d->mocap_quat[4 * mp.mocap + k] = qq[k];
            } else {
                for (int k = 0; k < 3; k++) m->geom_pos[3 * mp.geom + k] = p[k];
                for (int k = 0; k < 4; k++) m->geom_quat[4 * mp.geom + k] = qq[k];
            }
        }
    }
    applyRobotParams(!simulating());
    if (massChanged) mj_setConst(m, d);
    mj_forward(m, d);
    return true;
}

// Live parameters of a gear (contacts, mass, bearing, motor, editor pose). True if the mass changed.
bool PhysicsWorld::patchGear(const PhysicsObject& o, const void* mapPtr) {
    Impl& I = *impl_;
    mjModel* m = I.m;
    mjData* d = I.d;
    const Impl::Map& mp = *(const Impl::Map*)mapPtr;
    bool massChanged = false;
    int body = mp.body;
    float tc = gearSolref(settings.timestep);
    if (body > 0)
        for (int gi = m->body_geomadr[body]; gi < m->body_geomadr[body] + m->body_geomnum[body]; gi++) {
            m->geom_friction[3 * gi] = std::max(o.friction, 0.0f);
            m->geom_contype[gi] = m->geom_conaffinity[gi] = objectContactBits(o);
            m->geom_solref[2 * gi] = tc;
            m->geom_solref[2 * gi + 1] = 1.0f;
        }
    glm::quat q = glm::normalize(o.rotation);
    double p[3] = {o.position.x, o.position.y, o.position.z}, qq[4] = {q.w, q.x, q.y, q.z};
    if (o.type == BodyType::Dynamic) {
        double mass = std::max(o.mass, 1e-3f);
        if (std::fabs(m->body_mass[body] - mass) > 1e-9) {
            double r = mass / m->body_mass[body];
            m->body_mass[body] = mass;
            for (int k = 0; k < 3; k++) m->body_inertia[3 * body + k] *= r;
            massChanged = true;
        }
        int ndof = mp.hinge ? 1 : 6;
        for (int k = 0; k < ndof; k++) m->dof_damping[mp.qvel + k] = std::max(o.damping, 0.0f) * mass;
        if (mp.hinge) {
            m->dof_frictionloss[mp.qvel] = o.gear.axleFriction;
            if (!simulating()) {  // the axle sits at the editor pose; the angle starts at 0
                for (int k = 0; k < 3; k++) m->body_pos[3 * body + k] = p[k];
                for (int k = 0; k < 4; k++) m->body_quat[4 * body + k] = qq[k];
                m->qpos0[mp.qpos] = d->qpos[mp.qpos] = 0.0;
            }
        } else if (!simulating()) {
            double qp[7] = {p[0], p[1], p[2], qq[0], qq[1], qq[2], qq[3]};
            for (int k = 0; k < 7; k++) m->qpos0[mp.qpos + k] = d->qpos[mp.qpos + k] = qp[k];
        }
        if (mp.act >= 0 && o.gear.motor == GearMotor::Speed) {
            float kv = gearMotorKv(o.gear), T = std::fabs(o.gear.motorTorque);
            m->actuator_gainprm[mjNGAIN * mp.act] = kv;
            m->actuator_biasprm[mjNBIAS * mp.act + 2] = -kv;
            m->actuator_forcerange[2 * mp.act] = -T;
            m->actuator_forcerange[2 * mp.act + 1] = T;
        }
    } else if (!simulating()) {
        for (int k = 0; k < 3; k++) m->body_pos[3 * body + k] = p[k];
        for (int k = 0; k < 4; k++) m->body_quat[4 * body + k] = qq[k];
        if (mp.mocap >= 0) {
            for (int k = 0; k < 3; k++) d->mocap_pos[3 * mp.mocap + k] = p[k];
            for (int k = 0; k < 4; k++) d->mocap_quat[4 * mp.mocap + k] = qq[k];
        }
    }
    return massChanged;
}

// ------------------------------------------------------------------ simulation
void PhysicsWorld::play() {
    if (state_ == SimState::Paused) {
        truncateAtCursor();  // (after a seek: the future recorded before is replaced by this new run)
        state_ = SimState::Playing;
        return;
    }
    impl_->rng.seed(12345);  // (same start, same noise: runs repeat exactly)
    impl_->rec.clear(), impl_->recTime.clear(), impl_->recCtrl.clear(), impl_->recBytes = 0, impl_->recGen = ~0ull;
    cursor_ = -1;
    if (state_ == SimState::Playing) return;
    state_ = SimState::Playing;
    accumulator_ = 0.0;
    jumpCooldown_ = 0.0f;
    dirty_ = false;
    startPending_ = true;  // stepping starts once the model (with the walker) is compiled
    requestCompile(true);  // fresh start from the editor poses
}

void PhysicsWorld::pause() {
    if (state_ == SimState::Playing) state_ = SimState::Paused;
}

void PhysicsWorld::reset() {
    endGrab();
    impl_->rec.clear(), impl_->recTime.clear(), impl_->recCtrl.clear(), impl_->recBytes = 0, impl_->recGen = ~0ull;
    cursor_ = -1;
    state_ = SimState::Edit;
    walkerWanted_ = false;
    walkMove_ = glm::vec2(0.0f);
    dirty_ = false;
    startPending_ = false;
    requestCompile(true);
}

void PhysicsWorld::stepOnce() {
    if (state_ == SimState::Edit) {
        play();
        state_ = SimState::Paused;
    }
    ensureModel();
    waitIdle();
    if (!impl_->m) return;
    int n = std::max(1, (int)std::lround(kFrame / impl_->m->opt.timestep));
    for (int i = 0; i < n; i++) stepPhysics();
}

void PhysicsWorld::update(float dt) {
    pollCompile(false);
    ensureModel();  // kept current in the background while editing too (picking, Play starts at once)
    stepsLastFrame_ = 0;
    auto stats = [&](int n, double ts) {
        statSteps_ += n;
        statSim_ += n * ts;
        statReal_ += dt;
        if (statReal_ >= 0.5) {
            stepsPerSec_ = (float)(statSteps_ / statReal_);
            realtimeFactor_ = (float)(statSim_ / statReal_);
            statSteps_ = 0;
            statSim_ = statReal_ = 0.0;
        }
    };
    if (state_ != SimState::Playing || !impl_->m || startPending_) {
        stats(0, 0.0);
        return;
    }
    double ts = impl_->m->opt.timestep;
    if (settings.maxSpeed && !grabbing()) {  // (holding something with the mouse: real time, so it follows the hand)
        // Fill the frame: the time left until the next redraw (minus what the rest of the frame took) is physics.
        float frameMs = 1000.0f / std::clamp(settings.renderHz, 1.0f, 240.0f);
        float otherMs = std::max(dt * 1000.0f - stepMs_, 0.0f);
        float budget = std::clamp(frameMs - otherMs, 1.0f, 250.0f);
        auto t0 = std::chrono::high_resolution_clock::now();
        int n = 0;
        float el = 0.0f;
        do {
            for (int k = 0; k < 4; k++, n++) stepPhysics();
            el = std::chrono::duration<float, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        } while (el < budget);
        stepMs_ = el;
        stepsLastFrame_ = n;
        accumulator_ = 0.0;
        stats(n, ts);
        return;
    }
    accumulator_ += (double)dt * std::clamp(settings.timeScale, 0.0f, 8.0f);
    int maxSteps = std::max(1, (int)(0.1 / ts));  // never more than 0.1 s of simulation per frame
    int n = (int)(accumulator_ / ts);
    if (n > maxSteps) {
        n = maxSteps;
        accumulator_ = 0.0;
    } else {
        accumulator_ -= n * ts;
    }
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n; i++) stepPhysics();
    stepMs_ = std::chrono::duration<float, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    stepsLastFrame_ = n;
    stats(n, ts);
}

void PhysicsWorld::startThread() {
    Impl& I = *impl_;
    if (I.threadRun) return;
    I.threadRun = true;
    I.thread = std::thread([this] {
        Impl& J = *impl_;
        auto last = std::chrono::steady_clock::now();
        while (J.threadRun) {
            {
                std::lock_guard<std::mutex> lk(J.frameLock);
                auto now = std::chrono::steady_clock::now();
                float dt = std::chrono::duration<float>(now - last).count();
                last = now;
                update(dt);  // (fixed steps owed by real time; fast-forward fills its budget)
            }
            std::this_thread::sleep_for(std::chrono::microseconds(800));
        }
    });
}

void PhysicsWorld::stopThread() {
    Impl& I = *impl_;
    if (!I.threadRun) return;
    I.threadRun = false;
    if (I.thread.joinable()) I.thread.join();
}

bool PhysicsWorld::threaded() const { return impl_->threadRun; }
void PhysicsWorld::lockFrame() {
    if (impl_->threadRun) impl_->frameLock.lock();
}
void PhysicsWorld::unlockFrame() {
    if (impl_->threadRun) impl_->frameLock.unlock();
}

// ------------------------------------------------------------------ recording
static const int kRecSpec = mjSTATE_INTEGRATION;  // everything mj_step reads: state, controls, applied forces, mocap

void PhysicsWorld::recordFrame() {
    Impl& I = *impl_;
    if (!settings.record || !I.m || !I.d) return;
    if (I.recGen != generation_) {  // (a rebuilt model has another state layout)
        I.rec.clear(), I.recTime.clear(), I.recCtrl.clear(), I.recBytes = 0;
        I.recGen = generation_;
        I.recNext = I.d->time;
    }
    if (I.d->time + 1e-9 < I.recNext) return;
    I.recNext = I.d->time + 1.0 / 60.0;
    int n = mj_stateSize(I.m, kRecSpec);
    std::vector<mjtNum> s(n);
    mj_getState(I.m, I.d, s.data(), kRecSpec);
    I.recBytes += s.size() * sizeof(mjtNum);
    I.rec.push_back(std::move(s));
    I.recTime.push_back(I.d->time);
    Impl::CtrlSnap cs;
    for (const auto& rt : I.robots)
        cs.robots.push_back({rt.polLast, rt.polTarget, rt.polCount, rt.polTime, rt.servoTime, rt.servoCmd, rt.servoGoal, rt.servoQueue, rt.polHist});
    std::ostringstream rs;
    rs << I.rng;
    cs.rng = rs.str();
    I.recCtrl.push_back(std::move(cs));
    // keep the last recordSeconds, and at most 1 GB
    while (!I.rec.empty() && (I.recTime.back() - I.recTime.front() > std::max(settings.recordSeconds, 1.0f) || I.recBytes > (1ull << 30))) {
        I.recBytes -= I.rec.front().size() * sizeof(mjtNum);
        I.rec.pop_front(), I.recTime.pop_front(), I.recCtrl.pop_front();
        if (cursor_ > 0) cursor_--;
    }
}

size_t PhysicsWorld::recordedFrames() const { return impl_->rec.size(); }
double PhysicsWorld::recordedTime(size_t i) const { return i < impl_->recTime.size() ? impl_->recTime[i] : 0.0; }
size_t PhysicsWorld::recordingBytes() const { return impl_->recBytes; }
uint64_t PhysicsWorld::recordedHash(size_t i) const {
    if (i >= impl_->rec.size()) return 0;
    uint64_t h = 1469598103934665603ull;
    const auto& v = impl_->rec[i];
    const uint8_t* p = (const uint8_t*)v.data();
    for (size_t k = 0; k < v.size() * sizeof(mjtNum); k++) h = (h ^ p[k]) * 1099511628211ull;
    return h;
}

bool PhysicsWorld::seek(size_t i) {
    Impl& I = *impl_;
    if (!simulating() || !I.m || i >= I.rec.size() || I.recGen != generation_) return false;
    state_ = SimState::Paused;
    endGrab();
    mj_setState(I.m, I.d, I.rec[i].data(), kRecSpec);
    if (i < I.recCtrl.size() && I.recCtrl[i].robots.size() == I.robots.size()) {
        const Impl::CtrlSnap& cs = I.recCtrl[i];
        for (size_t k = 0; k < I.robots.size(); k++) {
            auto& rt = I.robots[k];
            const auto& c = cs.robots[k];
            rt.polLast = c.polLast, rt.polTarget = c.polTarget, rt.polCount = c.polCount, rt.polTime = c.polTime;
            rt.servoTime = c.servoTime, rt.servoCmd = c.servoCmd, rt.servoGoal = c.servoGoal, rt.servoQueue = c.servoQueue;
            rt.polHist = c.polHist;
        }
        std::istringstream rs(cs.rng);
        rs >> I.rng;
    }
    mj_forward(I.m, I.d);
    cursor_ = (long long)i;
    return true;
}

void PhysicsWorld::live() {
    Impl& I = *impl_;
    if (I.rec.empty()) return;
    seek(I.rec.size() - 1);
    cursor_ = -1;
}

void PhysicsWorld::truncateAtCursor() {
    Impl& I = *impl_;
    if (cursor_ < 0) return;
    size_t keep = (size_t)cursor_ + 1;
    while (I.rec.size() > keep) {
        I.recBytes -= I.rec.back().size() * sizeof(mjtNum);
        I.rec.pop_back(), I.recTime.pop_back(), I.recCtrl.pop_back();
    }
    I.recNext = I.d ? I.d->time + 1.0 / 60.0 : 0.0;
    cursor_ = -1;
}

void PhysicsWorld::beginUpdate(float dt) {
    finishUpdate();
    impl_->stepJob = std::async(std::launch::async, [this, dt] { update(dt); });
}

void PhysicsWorld::finishUpdate() {
    if (impl_->stepJob.valid()) impl_->stepJob.get();
}

double PhysicsWorld::simTime() const { return impl_->d ? impl_->d->time : 0.0; }
int PhysicsWorld::contactCount() const { return impl_->d ? impl_->d->ncon : 0; }

void PhysicsWorld::applyControls() {
    Impl& I = *impl_;
    mjModel* m = I.m;
    mjData* d = I.d;
    mju_zero(d->xfrc_applied, 6 * m->nbody);

    // ---- robot actuators: the control panel's commands (servos without one hold the starting pose)
    for (const auto& rt : I.robots) {
        const RobotDesc* rd = nullptr;
        for (const RobotDesc& r : robots_)
            if (r.id == rt.info.id) rd = &r;
        if (!rd) continue;
        for (size_t k = 0; k < rt.info.actuators.size(); k++) {
            const RobotActuator& a = rt.info.actuators[k];
            auto c = rd->ctrl.find(a.name);
            float v = c != rd->ctrl.end() ? c->second : (k < rt.holdTarget.size() ? rt.holdTarget[k] : 0.0f);
            if (a.limited) v = std::clamp(v, a.lo, a.hi);
            d->ctrl[a.index] = v;
        }
    }

    // ---- joints held from the Robots page while simulating (see RobotDesc::jointTarget)
    for (const auto& rt : I.robots) {
        const RobotDesc* rd = nullptr;
        for (const RobotDesc& r : robots_)
            if (r.id == rt.info.id) rd = &r;
        if (!rd || rd->jointTarget.empty()) continue;
        for (const auto& [name, target] : rd->jointTarget) {
            int k = -1;
            for (size_t i = 0; i < rt.info.joints.size(); i++)
                if (rt.info.joints[i].name == name) k = (int)i;
            if (k < 0) continue;
            const RobotJoint& j = rt.info.joints[k];
            if (j.type < 2 || j.qpos < 0 || j.dof < 0) continue;  // (hinge / slide only)
            float t = j.limited ? std::clamp(target, j.lo, j.hi) : target;
            const RobotActuator* act = nullptr;
            for (const RobotActuator& a : rt.info.actuators)
                if (a.joint == k && (a.kind == ActuatorKind::Position || a.kind == ActuatorKind::Motor) && !act) act = &a;
            if (act && act->kind == ActuatorKind::Position) {
                d->ctrl[act->index] = act->limited ? std::clamp(t, act->lo, act->hi) : t;
            } else if (act) {  // torque motor: a stiff, critically damped PD towards the target (6 Hz)
                double M = std::max(m->dof_M0[j.dof], 1e-4), wn = 2.0 * 3.14159265 * 6.0;
                double tau = M * wn * wn * (t - d->qpos[j.qpos]) - 2.0 * M * wn * d->qvel[j.dof];
                double gear = m->actuator_gear[6 * act->index];
                double u = tau / (std::fabs(gear) > 1e-9 ? gear : 1.0);
                if (act->limited) u = std::clamp(u, (double)act->lo, (double)act->hi);
                d->ctrl[act->index] = u;
            } else {  // no motor: the joint is set (kinematic)
                d->qpos[j.qpos] = t;
                d->qvel[j.dof] = 0.0;
            }
        }
    }

    // ---- position servos as real ones (sim-to-real): command delay -> deadband -> limited speed -> gear backlash ->
    // torque that falls with speed. Without a preset: the URDF's velocity / effort limits, else servoSpeed.
    for (auto& rt : I.robots) {
        if (rt.pol) continue;  // (a trained policy commands its robot as it was trained)
        const RobotDesc* rd = nullptr;
        for (const RobotDesc& r : robots_)
            if (r.id == rt.info.id) rd = &r;
        size_t n = rt.info.actuators.size();
        if (rt.origForce.size() != n) {
            rt.origForce.resize(n);
            for (size_t k = 0; k < n; k++) {
                int ai = rt.info.actuators[k].index;
                rt.origForce[k] = {(double)m->actuator_forcelimited[ai], m->actuator_forcerange[2 * ai], m->actuator_forcerange[2 * ai + 1]};
            }
        }
        bool restart = rt.servoCmd.size() != n || d->time < rt.servoTime || rt.servoTime < 0.0;
        if (restart) {
            rt.servoCmd.assign(n, 0.0);
            rt.servoGoal.assign(n, 0.0);
            rt.servoQueue.assign(n, {});
        }
        double dt = rt.servoTime >= 0.0 && !restart ? d->time - rt.servoTime : 0.0;
        rt.servoTime = d->time;
        for (size_t k = 0; k < n; k++) {
            const RobotActuator& a = rt.info.actuators[k];
            if (a.kind != ActuatorKind::Position || a.joint < 0) continue;
            const RobotJoint& j = rt.info.joints[a.joint];
            const ServoPreset* sp = rd && j.type == 3 ? servoPresetFor(*rd, a) : nullptr;
            double q = j.qpos >= 0 ? d->qpos[j.qpos] : 0.0, qd = j.dof >= 0 ? d->qvel[j.dof] : 0.0;
            double target = d->ctrl[a.index];
            if (restart) rt.servoCmd[k] = rt.servoGoal[k] = j.qpos >= 0 ? q : target;  // (from where it is)
            // delay: the newest command at least `delay` old
            double delayed = target;
            if (sp && sp->delay > 0.0f) {
                auto& qu = rt.servoQueue[k];
                qu.emplace_back(d->time, target);
                delayed = rt.servoGoal[k];
                while (!qu.empty() && qu.front().first <= d->time - sp->delay) {
                    delayed = qu.front().second;
                    qu.pop_front();
                }
                if (qu.size() > 4000) qu.pop_front();
            }
            // deadband: small changes of the command are ignored
            if (!sp || std::fabs(delayed - rt.servoGoal[k]) > sp->deadband) rt.servoGoal[k] = delayed;
            // speed
            double vmax = sp && sp->speed > 0.0f ? sp->speed
                          : settings.urdfLimits && a.urdfVelocity > 0.0f ? a.urdfVelocity * std::max(settings.servoSpeed, 0.0f)
                                                                           : (j.type == 2 ? 0.3 : 2.0) * settings.servoSpeed;
            if (vmax <= 0.0 && !sp) rt.servoCmd[k] = rt.servoGoal[k];  // (servoSpeed 0: instant)
            else {
                double step = std::max(vmax, 1e-6) * std::max(dt, m->opt.timestep);
                rt.servoCmd[k] += std::clamp(rt.servoGoal[k] - rt.servoCmd[k], -step, step);
            }
            double out = rt.servoCmd[k];
            // backlash: no push while the error is inside the gears' free play
            if (sp && sp->backlash > 0.0f && j.qpos >= 0) {
                double e = out - q, half = 0.5 * sp->backlash;
                out = q + (e > 0.0 ? std::max(0.0, e - half) : std::min(0.0, e + half));
            }
            d->ctrl[a.index] = out;
            // torque: stall torque, falling linearly with speed (never under 15 %); else the model's own limit
            int ai = a.index;
            if (sp && sp->torque > 0.0f) {
                double frac = sp->speed > 0.0f ? std::max(0.15, 1.0 - std::fabs(qd) / sp->speed) : 1.0;
                double fm = sp->torque * frac;
                m->actuator_forcelimited[ai] = 1;
                m->actuator_forcerange[2 * ai] = -fm;
                m->actuator_forcerange[2 * ai + 1] = fm;
            } else {
                m->actuator_forcelimited[ai] = (mjtByte)rt.origForce[k][0];
                m->actuator_forcerange[2 * ai] = rt.origForce[k][1];
                m->actuator_forcerange[2 * ai + 1] = rt.origForce[k][2];
            }
        }
    }

    // ---- trained policies: observations -> network -> joint targets at the control rate, PD torques every step
    for (auto& rt : I.robots) {
        const RobotDesc* rd = nullptr;
        for (const RobotDesc& r : robots_)
            if (r.id == rt.info.id) rd = &r;
        if (!rd) continue;
        bindPolicy(&rt, *rd);
        if (rt.pol) runPolicy(&rt, *rd);
    }

    // ---- gear motors: target speed (rad/s) or torque (N*m)
    for (uint32_t id : I.gearMotors) {
        const PhysicsObject* o = lookup(id);
        auto it = I.byId.find(id);
        if (!o || it == I.byId.end() || it->second.act < 0) continue;
        d->ctrl[it->second.act] = o->gear.motor == GearMotor::Speed ? o->gear.motorRpm * kTwoPi / 60.0f : o->gear.motorTorque;
    }

    // ---- robot part grabbed with the mouse: the same spring, sized by the whole robot's mass
    if (grabId_ == kGrabRobot && grabBody_ > 0 && grabBody_ < m->nbody) {
        int b = grabBody_;
        glm::vec3 p = v3(d->xpos + 3 * b);
        glm::vec3 pa = p + rotate(d->xmat + 9 * b, grabLocal_);
        mjtNum vel[6];
        mj_objectVelocity(m, d, mjOBJ_BODY, b, vel, 0);
        glm::vec3 ang = v3(vel), lin = v3(vel + 3);
        glm::vec3 va = lin + glm::cross(ang, pa - p);
        float M = std::max(0.5f * (float)m->body_subtreemass[m->body_rootid[b]], (float)m->body_mass[b]);
        float w = std::max(settings.dragStiffness, 1.0f);
        glm::vec3 F = M * w * w * (grabTarget_ - pa) - 2.0f * M * w * va;
        float fmax = M * 60.0f + 50.0f;
        float fl = glm::length(F);
        if (fl > fmax) F *= fmax / fl;
        glm::vec3 com = v3(d->xipos + 3 * b);
        glm::vec3 T = glm::cross(pa - com, F);
        mjtNum* x = d->xfrc_applied + 6 * b;
        x[0] = F.x, x[1] = F.y, x[2] = F.z, x[3] = T.x, x[4] = T.y, x[5] = T.z;
    }

    // ---- mouse grab
    if (grabId_ && grabId_ != kGrabRobot) {
        auto it = I.byId.find(grabId_);
        if (it != I.byId.end()) {
            const Impl::Map& mp = it->second;
            int b = mp.body;
            if (mp.mocap >= 0) {
                // Kinematic: follows the mouse exactly (infinite mass, shoves everything).
                glm::vec3 off = rotate(d->xmat + 9 * b, grabLocal_);
                glm::vec3 p = grabTarget_ - off;
                mjtNum* mp3 = d->mocap_pos + 3 * mp.mocap;
                mp3[0] = p.x, mp3[1] = p.y, mp3[2] = p.z;
            } else if (mp.qvel >= 0) {
                // Dynamic: critically damped spring on the grabbed point, force capped so heavy things resist.
                glm::vec3 p = v3(d->xpos + 3 * b);
                glm::vec3 pa = p + rotate(d->xmat + 9 * b, grabLocal_);
                mjtNum vel[6];
                mj_objectVelocity(m, d, mjOBJ_BODY, b, vel, 0);
                glm::vec3 ang = v3(vel), lin = v3(vel + 3);
                glm::vec3 va = lin + glm::cross(ang, pa - p);
                float M = (float)m->body_mass[b];
                float w = std::max(settings.dragStiffness, 1.0f);
                glm::vec3 F = M * w * w * (grabTarget_ - pa) - 2.0f * M * w * va - M * glm::vec3(v3(m->opt.gravity));
                float fmax = M * 120.0f + 50.0f;
                float fl = glm::length(F);
                if (fl > fmax) F *= fmax / fl;
                glm::vec3 com = v3(d->xipos + 3 * b);
                float I3 = (float)(m->body_inertia[3 * b] + m->body_inertia[3 * b + 1] + m->body_inertia[3 * b + 2]) / 3.0f;
                glm::vec3 T = glm::cross(pa - com, F) - ang * (I3 * w * 0.6f);
                mjtNum* x = d->xfrc_applied + 6 * b;
                x[0] = F.x, x[1] = F.y, x[2] = F.z, x[3] = T.x, x[4] = T.y, x[5] = T.z;
            }
        }
    }

    // ---- walker: horizontal velocity controller with a force limit (so heavy objects resist being pushed)
    if (I.walkerBody >= 0) {
        mjtNum* v = d->qvel + I.wv;
        mjtNum* f = d->qfrc_applied + I.wv;
        float M = (float)m->body_mass[I.walkerBody];
        glm::vec2 target = walkMove_ * settings.walkSpeed * (walkRun_ ? 2.2f : 1.0f);
        glm::vec2 cur((float)v[0], (float)v[1]);
        float control = walkerGrounded_ ? 1.0f : 0.25f;  // little air control
        glm::vec2 F = M * (target - cur) / 0.08f * control;
        float fmax = (60.0f + 2500.0f * std::clamp(settings.pushStrength, 0.0f, 1.0f)) * control;
        float fl = glm::length(F);
        if (fl > fmax) F *= fmax / fl;
        f[0] = F.x;
        f[1] = F.y;
        f[2] = 0.0;
        if (walkJump_ && walkerGrounded_ && jumpCooldown_ <= 0.0f) {
            v[2] = std::max((float)v[2], 0.0f) + settings.jumpSpeed;
            jumpCooldown_ = 0.3f;
            walkerGrounded_ = false;
        }
    }
}

void PhysicsWorld::stepPhysics() {
    Impl& I = *impl_;
    applyControls();
    mj_step(I.m, I.d);
    recordFrame();
    jumpCooldown_ = std::max(0.0f, jumpCooldown_ - (float)I.m->opt.timestep);
    if (I.walkerGeom >= 0) {
        bool g = false;
        for (int i = 0; i < I.d->ncon && !g; i++) {
            const mjContact& c = I.d->contact[i];
            if (c.geom[0] != I.walkerGeom && c.geom[1] != I.walkerGeom) continue;
            float nz = (float)c.frame[2];  // normal points from geom[0] to geom[1]
            if (c.geom[0] == I.walkerGeom) nz = -nz;
            if (nz > 0.5f && c.dist < 0.01) g = true;
        }
        walkerGrounded_ = g;
    }
}

bool PhysicsWorld::pose(uint32_t id, glm::vec3& pos, glm::quat& rot) const {
    const Impl& I = *impl_;
    if (simulating() && I.d) {
        auto it = I.byId.find(id);
        if (it != I.byId.end()) {
            const Impl::Map& mp = it->second;
            if (mp.hinge) {  // the axle frame (body_pos / body_quat) turned by the hinge angle
                const mjtNum* bp = I.m->body_pos + 3 * mp.body;
                const mjtNum* bq = I.m->body_quat + 4 * mp.body;
                pos = glm::vec3((float)bp[0], (float)bp[1], (float)bp[2]);
                rot = glm::normalize(glm::quat((float)bq[0], (float)bq[1], (float)bq[2], (float)bq[3]) *
                                     glm::angleAxis((float)I.d->qpos[mp.qpos], glm::vec3(0, 0, 1)));
                return true;
            }
            if (mp.qpos >= 0) {
                const mjtNum* q = I.d->qpos + mp.qpos;
                pos = glm::vec3((float)q[0], (float)q[1], (float)q[2]);
                rot = glm::normalize(glm::quat((float)q[3], (float)q[4], (float)q[5], (float)q[6]));
                return true;
            }
            if (mp.mocap >= 0) {
                const mjtNum* p = I.d->mocap_pos + 3 * mp.mocap;
                const mjtNum* q = I.d->mocap_quat + 4 * mp.mocap;
                pos = glm::vec3((float)p[0], (float)p[1], (float)p[2]);
                rot = glm::normalize(glm::quat((float)q[0], (float)q[1], (float)q[2], (float)q[3]));
                return true;
            }
        }
    }
    if (const PhysicsObject* o = lookup(id)) {
        pos = o->position;
        rot = glm::normalize(o->rotation);
        return true;
    }
    return false;
}

glm::vec3 PhysicsWorld::velocity(uint32_t id) const {
    const Impl& I = *impl_;
    if (!simulating() || !I.d) return glm::vec3(0.0f);
    auto it = I.byId.find(id);
    if (it == I.byId.end() || it->second.qvel < 0 || it->second.hinge) return glm::vec3(0.0f);
    return v3(I.d->qvel + it->second.qvel);
}

void PhysicsWorld::setSceneColliders(std::vector<std::vector<glm::vec3>> pieces) {
    scenePieces_ = std::make_shared<const std::vector<std::vector<glm::vec3>>>(std::move(pieces));
    sceneVersion_++;
    dirty_ = true;
}

// ------------------------------------------------------------------ queries / interaction
bool PhysicsWorld::raycast(const glm::vec3& origin, const glm::vec3& dir, float maxDist, RayHit& hit) {
    ensureModel();
    Impl& I = *impl_;
    if (!I.m) waitIdle();  // nothing to cast against yet
    if (!I.m) return false;
    glm::vec3 dn = glm::normalize(dir);
    mjtNum pnt[3] = {origin.x, origin.y, origin.z}, vec[3] = {dn.x, dn.y, dn.z}, nrm[3] = {0, 0, 1};
    int geom = -1;
    mjtNum t = mj_ray(I.m, I.d, pnt, vec, nullptr, 1, I.walkerBody, &geom, nrm);
    if (t < 0.0 || geom < 0 || t > maxDist) return false;
    hit.distance = (float)t;
    hit.point = origin + dn * (float)t;
    hit.normal = v3(nrm);
    hit.objectId = geom < (int)I.geomObject.size() ? I.geomObject[geom] : 0;
    hit.robotId = geom < (int)I.geomRobot.size() ? I.geomRobot[geom] : 0;
    hit.body = I.m->geom_bodyid[geom];
    hit.geom = geom;
    hit.ground = geom == I.groundGeom;
    hit.scene = geom >= I.sceneGeomBegin && geom < I.sceneGeomEnd;
    return hit.objectId != 0 || hit.robotId != 0 || hit.ground || hit.scene;
}

void PhysicsWorld::beginGrab(uint32_t id, const glm::vec3& worldPoint) {
    ensureModel();
    Impl& I = *impl_;
    auto it = I.byId.find(id);
    if (!simulating() || it == I.byId.end() || it->second.type == BodyType::Static) return;
    int b = it->second.body;
    grabId_ = id;
    grabLocal_ = rotateT(I.d->xmat + 9 * b, worldPoint - v3(I.d->xpos + 3 * b));
    grabTarget_ = worldPoint;
}

void PhysicsWorld::endGrab() {
    grabId_ = 0;
    if (impl_->d) mju_zero(impl_->d->xfrc_applied, 6 * impl_->m->nbody);
}

glm::vec3 PhysicsWorld::grabPoint() const {
    const Impl& I = *impl_;
    if (grabId_ == kGrabRobot && I.d && grabBody_ > 0 && grabBody_ < I.m->nbody)
        return v3(I.d->xpos + 3 * grabBody_) + rotate(I.d->xmat + 9 * grabBody_, grabLocal_);
    auto it = I.byId.find(grabId_);
    if (!grabId_ || it == I.byId.end()) return grabTarget_;
    int b = it->second.body;
    return v3(I.d->xpos + 3 * b) + rotate(I.d->xmat + 9 * b, grabLocal_);
}

// ------------------------------------------------------------------ walker
bool PhysicsWorld::walkerActive() const { return simulating() && impl_->walkerBody >= 0; }

void PhysicsWorld::spawnWalker(const glm::vec3& feet) {
    walkerWanted_ = true;
    walkerSpawn_ = feet;
    walkerFresh_ = true;
    walkerGrounded_ = false;
    dirty_ = true;
}

void PhysicsWorld::walkerInput(const glm::vec2& move, bool run, bool jump) {
    float l = glm::length(move);
    walkMove_ = l > 1.0f ? move / l : move;
    walkRun_ = run;
    walkJump_ = jump;
}

glm::vec3 PhysicsWorld::walkerFeet() const {
    const Impl& I = *impl_;
    if (I.walkerBody < 0 || !I.d) return walkerSpawn_;
    glm::vec3 c = I.walkerCenter0 + v3(I.d->qpos + I.wq);
    return c - glm::vec3(0.0f, 0.0f, settings.walkerHeight * 0.5f);
}

glm::vec3 PhysicsWorld::walkerEye() const {
    return walkerFeet() + glm::vec3(0.0f, 0.0f, std::max(settings.walkerHeight - 0.12f, 0.1f));
}

// ================================================================== robots
const char* actuatorKindName(ActuatorKind k) {
    switch (k) {
        case ActuatorKind::Motor: return "Motor (torque)";
        case ActuatorKind::Position: return "Position servo";
        case ActuatorKind::Velocity: return "Velocity servo";
        default: return "Other";
    }
}

static std::string robotPrefix(uint32_t id) { return "r" + std::to_string(id) + "/"; }

static uint64_t hashStr(const std::string& s, uint64_t h = 1469598103934665603ull) {
    for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
    return h;
}

uint32_t PhysicsWorld::addRobot(const std::string& path, const glm::vec3& position, std::string* error, std::string* warnings) {
    // Load and compile it alone now, to report errors right away (the real load happens with the model compile).
    std::string err;
    std::unordered_map<std::string, float> startPose;
    urdf::setCollisionDetail(settings.collisionDetail);
    g_useUrdfLimits = settings.urdfLimits;
    mjSpec* s = loadRobotSpec(path, err, warnings, &startPose);
    float lift = 0.0f;  // raise so nothing starts below the floor (e.g. a URDF base plate under the file's origin)
    if (s) {
        mjSpec* c = mj_copySpec(s);
        mjModel* m = c ? mj_compile(c, nullptr) : nullptr;
        if (!m) {
            err = c ? mjs_getError(c) : "cannot copy the robot";
            mj_deleteSpec(s);
            s = nullptr;
        } else {
            mjData* d = mj_makeData(m);
            for (int j = 0; j < m->njnt; j++) {
                const char* jn = mj_id2name(m, mjOBJ_JOINT, j);
                auto sp = jn ? startPose.find(jn) : startPose.end();
                if (sp != startPose.end()) d->qpos[m->jnt_qposadr[j]] = sp->second;
            }
            mj_kinematics(m, d);
            float minZ = 0.0f;
            for (int g = 0; g < m->ngeom; g++) {
                if (m->geom_type[g] == mjGEOM_PLANE || (m->geom_contype[g] == 0 && m->geom_conaffinity[g] == 0)) continue;
                const mjtNum* R = d->geom_xmat + 9 * g;
                const mjtNum* a = m->geom_aabb + 6 * g;  // local centre, half sizes
                double z = d->geom_xpos[3 * g + 2] + R[6] * a[0] + R[7] * a[1] + R[8] * a[2] -
                           (std::fabs(R[6]) * a[3] + std::fabs(R[7]) * a[4] + std::fabs(R[8]) * a[5]);
                minZ = std::min(minZ, (float)z);
            }
            if (minZ < -1e-4f) lift = -minZ;
            mj_deleteData(d);
            mj_deleteModel(m);
        }
        if (c) mj_deleteSpec(c);
    }
    if (!s) {
        if (error) *error = err;
        return 0;
    }
    RobotDesc rd;
    rd.id = nextRobotId_++;
    rd.path = path;
    rd.position = position + glm::vec3(0.0f, 0.0f, lift);
    rd.initPose = startPose;
    const char* mn = s->modelname ? mjs_getString(s->modelname) : nullptr;
    bool ros = urdf::isUrdf(path) || urdf::isXacro(path);
    if (mn && mn[0] && strcmp(mn, "MuJoCo Model") != 0 && !ros) rd.name = mn;  // (URDF names are often generic)
    else {  // no real model name: the file name without its extension
        size_t a = path.find_last_of("/\\");
        rd.name = path.substr(a == std::string::npos ? 0 : a + 1);
        size_t dot = rd.name.find_last_of('.');
        if (dot != std::string::npos && dot > 0) rd.name.resize(dot);
        if (rd.name.size() > 5 && rd.name.compare(rd.name.size() - 5, 5, ".urdf") == 0) rd.name.resize(rd.name.size() - 5);  // (x.urdf.xacro)
    }
    mj_deleteSpec(s);
    robots_.push_back(rd);
    dirty_ = true;
    return rd.id;
}

bool PhysicsWorld::setRobotPose(uint32_t id, const glm::vec3& p, const glm::quat& q, const std::vector<std::pair<int, float>>& joints) {
    Impl& I = *impl_;
    if (!I.m || simulating()) return false;
    for (auto& rt : I.robots) {
        if (rt.info.id != id) continue;
        mjModel* m = I.m;
        mjData* d = I.d;
        if (!rt.rootFree.empty() && rt.rootFree[0] >= 0) {
            int a = rt.rootFree[0];
            d->qpos[a] = p.x, d->qpos[a + 1] = p.y, d->qpos[a + 2] = p.z;
            d->qpos[a + 3] = q.w, d->qpos[a + 4] = q.x, d->qpos[a + 5] = q.y, d->qpos[a + 6] = q.z;
        }
        for (const auto& [k, v] : joints)
            if (k >= 0 && k < (int)rt.jointIds.size()) d->qpos[m->jnt_qposadr[rt.jointIds[k]]] = v;
        mj_kinematics(m, d);
        return true;
    }
    return false;
}

// ------------------------------------------------------------------ trained policies
static void quatRotateInverse(const mjtNum* q, const mjtNum* v, float* out) {
    mjtNum c[4] = {q[0], -q[1], -q[2], -q[3]}, r[3];
    mju_rotVecQuat(r, v, c);
    out[0] = (float)r[0], out[1] = (float)r[1], out[2] = (float)r[2];
}

// (Re)binds the robot's policy when RobotDesc::policy changed: loads it (cached by path) and maps its joints, motors
// and bodies onto this robot by name.
void PhysicsWorld::bindPolicy(void* rtp, const RobotDesc& rd) {
    Impl& I = *impl_;
    auto& rt = *static_cast<Impl::RobotRt*>(rtp);
    if (rt.polBound && rt.polPath == rd.policy) return;
    rt.polBound = true;
    rt.polPath = rd.policy;
    rt.pol.reset();
    rt.polError.clear();
    rt.polTime = -1.0;
    if (rd.policy.empty()) return;
    std::shared_ptr<const policy::Policy> P;
    auto c = I.policyCache.find(rd.policy);
    if (c != I.policyCache.end()) P = c->second;
    else if (I.policyErrors.count(rd.policy)) rt.polError = I.policyErrors[rd.policy];
    else {
        std::string err;
        P = policy::load(rd.policy, err);
        if (P) I.policyCache[rd.policy] = P;
        else rt.polError = I.policyErrors[rd.policy] = err;
    }
    if (!P) return;
    const mjModel* m = I.m;
    rt.polFreeQ = rt.polFreeD = -1;
    for (const RobotJoint& j : rt.info.joints)
        if (j.type == mjJNT_FREE) {
            rt.polFreeQ = j.qpos;
            rt.polFreeD = j.dof;
            break;
        }
    if (P->floating && rt.polFreeQ < 0) {
        rt.polError = "the policy was trained on a free-moving robot; this one is fixed to the world";
        return;
    }
    if (!P->floating && rt.polFreeQ >= 0) {
        rt.polError = "the policy was trained on a robot fixed to the world; this one moves freely";
        return;
    }
    rt.polBase = rt.polFreeQ >= 0 ? m->jnt_bodyid[rt.jointIds[0]] : (rt.roots.empty() ? -1 : rt.roots[0]);
    for (size_t j = 0; j < rt.info.joints.size(); j++)  // (the free joint's body is the base)
        if (rt.info.joints[j].type == mjJNT_FREE) rt.polBase = m->jnt_bodyid[rt.jointIds[j]];
    auto jointIndex = [&](const std::string& name) {
        for (size_t j = 0; j < rt.info.joints.size(); j++)
            if (rt.info.joints[j].name == name) return (int)j;
        return -1;
    };
    int n = P->numActions;
    rt.polQ.assign(n, -1), rt.polD.assign(n, -1), rt.polAct.assign(n, -1), rt.polKind.assign(n, 0), rt.polGroup.assign(n, 0);
    for (size_t gi = 0; gi < P->groups.size(); gi++) {
        const policy::Policy::Group& g = P->groups[gi];
        for (int i = 0; i < g.size; i++) {
            int k = g.start + i, ji = jointIndex(g.joints[i]);
            if (ji < 0) {
                rt.polError = "the robot has no joint " + g.joints[i];
                return;
            }
            rt.polQ[k] = rt.info.joints[ji].qpos, rt.polD[k] = rt.info.joints[ji].dof, rt.polGroup[k] = (int)gi;
            for (const RobotActuator& a : rt.info.actuators) {
                if (a.joint != ji) continue;
                // what can carry the group's control: a motor always (Electro computes the servo); a servo of the
                // group's own kind (its own gains)
                if (a.kind == ActuatorKind::Motor) rt.polAct[k] = a.index, rt.polKind[k] = 0;
                else if (a.kind == ActuatorKind::Position && g.type == policy::Act::Position) rt.polAct[k] = a.index, rt.polKind[k] = 1;
                else if (a.kind == ActuatorKind::Velocity && g.type == policy::Act::Velocity) rt.polAct[k] = a.index, rt.polKind[k] = 2;
            }
            if (rt.polAct[k] < 0) {
                rt.polError = "no motor can drive " + g.joints[i] + " the way the policy was trained (" +
                              (g.type == policy::Act::Position ? "position" : g.type == policy::Act::Velocity ? "speed" : "torque") + ")";
                return;
            }
        }
    }
    rt.polObsQ.assign(P->obsJoints.size(), -1), rt.polObsD.assign(P->obsJoints.size(), -1);
    for (size_t i = 0; i < P->obsJoints.size(); i++) {
        int ji = jointIndex(P->obsJoints[i]);
        if (ji < 0) {
            rt.polError = "the robot has no joint " + P->obsJoints[i];
            return;
        }
        rt.polObsQ[i] = rt.info.joints[ji].qpos, rt.polObsD[i] = rt.info.joints[ji].dof;
    }
    rt.polIdle.clear();
    for (const auto& [joint, ctrl] : P->idle) {
        int ji = jointIndex(joint);
        for (const RobotActuator& a : rt.info.actuators)
            if (ji >= 0 && a.joint == ji) rt.polIdle.push_back({a.index, ctrl});
    }
    std::string prefix = "r" + std::to_string(rd.id) + "/";
    rt.polBody.assign(P->obs.size(), -1);
    for (size_t t = 0; t < P->obs.size(); t++)
        if (P->obs[t].kind == policy::Obs::BodyPosition) {
            rt.polBody[t] = mj_name2id(m, mjOBJ_BODY, (prefix + P->obs[t].name).c_str());
            if (rt.polBody[t] < 0) {
                rt.polError = "the robot has no body " + P->obs[t].name;
                return;
            }
        }
    rt.pol = P;
}

// The base's pose and velocities as training reads them (tools/train/brt_env.py): a free base from its joint (linear
// velocity in the world, angular in the body frame), a fixed base from its body (no velocities).
static void policyBase(const mjData* d, int freeQ, int freeD, int baseBody, mjtNum pos[3], mjtNum quat[4], mjtNum lin[3], mjtNum ang[3]) {
    if (freeQ >= 0) {
        for (int i = 0; i < 3; i++) pos[i] = d->qpos[freeQ + i], lin[i] = d->qvel[freeD + i], ang[i] = d->qvel[freeD + 3 + i];
        for (int i = 0; i < 4; i++) quat[i] = d->qpos[freeQ + 3 + i];
    } else {
        for (int i = 0; i < 3; i++) pos[i] = d->xpos[3 * baseBody + i], lin[i] = ang[i] = 0.0;
        for (int i = 0; i < 4; i++) quat[i] = d->xquat[4 * baseBody + i];
    }
}

// A world point in the base's frame.
static void toBase(const mjtNum pos[3], const mjtNum quat[4], const mjtNum* p, float* out) {
    mjtNum v[3] = {p[0] - pos[0], p[1] - pos[1], p[2] - pos[2]};
    quatRotateInverse(quat, v, out);
}

// One physics step of a policy-driven robot. Matches tools/train/brt_env.py: every control_dt the observation is
// built from the current state and the network gives the actions; each group turns its slice into joint targets
// (position: offset + scale x action, held by a PD servo), speeds (velocity servo) or torques, applied every physics
// step within the force limits training used. Motors no group drives get the control training gave them.
void PhysicsWorld::runPolicy(void* rtp, const RobotDesc& rd) {
    Impl& I = *impl_;
    auto& rt = *static_cast<Impl::RobotRt*>(rtp);
    const policy::Policy& P = *rt.pol;
    mjModel* m = I.m;
    mjData* d = I.d;
    int n = P.numActions;
    if (rt.polTime < 0.0 || d->time < rt.polTime - 1e-9) {  // start / reset
        rt.polLast.assign(n, 0.0f);
        rt.polTarget.assign(n, 0.0f);
        for (int i = 0; i < n; i++) rt.polTarget[i] = P.groups[rt.polGroup[i]].type == policy::Act::Position ? P.defaultPos[i] : 0.0f;
        rt.polCount = 0;
        rt.probe = {};
    }
    int decim = std::max(1, (int)std::lround(P.controlDt / m->opt.timestep));
    if (rt.polCount % decim == 0) {
        mjtNum bp[3], bq[4], bl[3], ba[3];
        policyBase(d, rt.polFreeQ, rt.polFreeD, rt.polBase, bp, bq, bl, ba);
        rt.polObs.resize(P.numObs);
        float* o = rt.polObs.data();
        glm::vec3 cmd = rd.command;
        if (P.command == policy::Cmd::Velocity && glm::length(glm::vec2(cmd)) < P.minSpeed) cmd.x = cmd.y = 0.0f;  // (as training)
        std::vector<float> lastBefore = rt.polLast;
        size_t ni = P.obsJoints.size();
        for (size_t ti = 0; ti < P.obs.size(); ti++) {
            const policy::Policy::Term& t = P.obs[ti];
            switch (t.kind) {
                case policy::Obs::BaseAngVel: for (int i = 0; i < 3; i++) o[i] = (float)ba[i]; break;  // (body frame)
                case policy::Obs::BaseLinVel: quatRotateInverse(bq, bl, o); break;
                case policy::Obs::ProjectedGravity: {
                    mjtNum g[3] = {0, 0, -1};
                    quatRotateInverse(bq, g, o);
                    break;
                }
                case policy::Obs::Command: o[0] = cmd.x, o[1] = cmd.y, o[2] = cmd.z; break;
                case policy::Obs::JointPos: for (size_t i = 0; i < ni; i++) o[i] = (float)d->qpos[rt.polObsQ[i]] - P.obsDefault[i]; break;
                case policy::Obs::JointVel: for (size_t i = 0; i < ni; i++) o[i] = (float)d->qvel[rt.polObsD[i]]; break;
                case policy::Obs::LastAction: for (int i = 0; i < n; i++) o[i] = rt.polLast[i]; break;
                case policy::Obs::BaseHeight: o[0] = (float)(bp[2] - (settings.ground ? settings.groundHeight : 0.0f)); break;
                case policy::Obs::BodyPosition: toBase(bp, bq, d->xpos + 3 * rt.polBody[ti], o); break;
                case policy::Obs::ObjectPosition: {  // the scene object of that name (none: where it was trained)
                    int body = -1;
                    for (const PhysicsObject& ob : objects_)
                        if (ob.name == t.name) {
                            auto it = I.byId.find(ob.id);
                            if (it != I.byId.end()) body = it->second.body;
                            break;
                        }
                    if (body >= 0) toBase(bp, bq, d->xpos + 3 * body, o);
                    else
                        for (const policy::Policy::Object& ob : P.objects)
                            if (ob.name == t.name) o[0] = ob.pos[0], o[1] = ob.pos[1], o[2] = ob.pos[2] - (float)bp[2];
                    break;
                }
            }
            o += t.size;
        }
        // sensors as a real robot has them: noise (the training noise x sensorNoise) and delay
        auto exact = [](policy::Obs k) { return k == policy::Obs::Command || k == policy::Obs::LastAction; };
        if (settings.sensorNoise > 0.0f) {
            std::mt19937& rng = I.rng;
            std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
            float* x = rt.polObs.data();
            for (const policy::Policy::Term& t : P.obs) {
                float nz = t.noise >= 0.0f ? t.noise
                           : t.kind == policy::Obs::BaseAngVel       ? 0.2f
                           : t.kind == policy::Obs::BaseLinVel       ? 0.1f
                           : t.kind == policy::Obs::ProjectedGravity ? 0.05f
                           : t.kind == policy::Obs::JointPos         ? 0.01f
                           : t.kind == policy::Obs::JointVel         ? 1.5f
                                                                     : 0.0f;
                if (!exact(t.kind))
                    for (int i = 0; i < t.size; i++) x[i] += uni(rng) * nz * settings.sensorNoise;
                x += t.size;
            }
        }
        if (settings.sensorDelayMs > 0.0f) {
            rt.polHist.emplace_back(d->time, rt.polObs);
            double cut = d->time - settings.sensorDelayMs * 0.001;
            while (rt.polHist.size() > 1 && rt.polHist[1].first <= cut) rt.polHist.pop_front();
            if (rt.polHist.front().first <= cut) {  // (the reading from `delay` ago; actions stay this step's)
                std::vector<float> old = rt.polHist.front().second;
                float* x = old.data();
                const float* now = rt.polObs.data();
                for (const policy::Policy::Term& t : P.obs) {
                    if (exact(t.kind))
                        for (int i = 0; i < t.size; i++) x[i] = now[i];
                    x += t.size, now += t.size;
                }
                rt.polObs = old;
            }
        } else rt.polHist.clear();
        for (int i = 0; i < P.numObs; i++) rt.polObs[i] *= P.obsScale[i];
        rt.polOut.resize(n);
        P.run(rt.polObs.data(), rt.polOut.data());
        for (int k = 0; k < n; k++) {
            const policy::Policy::Group& g = P.groups[rt.polGroup[k]];
            int i = k - g.start;
            float a = std::clamp(rt.polOut[k], -g.clip, g.clip);
            rt.polLast[k] = a;
            rt.polTarget[k] = g.type == policy::Act::Position ? g.offset[i] + g.scale * a : g.scale * a;  // (target / speed / torque)
        }
        PolicyProbe& pr = rt.probe;
        pr.time = d->time;
        pr.steps = rt.polCount / decim + 1;
        for (int i = 0; i < 3; i++) pr.command[i] = rd.command[i];
        pr.obs = rt.polObs;
        pr.action = rt.polOut;
        pr.last = lastBefore;
        pr.qpos.assign(bp, bp + 3), pr.qpos.insert(pr.qpos.end(), bq, bq + 4);
        pr.qvel.assign(bl, bl + 3), pr.qvel.insert(pr.qvel.end(), ba, ba + 3);
        for (size_t i = 0; i < ni; i++) pr.qpos.push_back((float)d->qpos[rt.polObsQ[i]]);
        for (size_t i = 0; i < ni; i++) pr.qvel.push_back((float)d->qvel[rt.polObsD[i]]);
        pr.objects.clear();
        for (const policy::Policy::Object& ob : P.objects)
            for (const PhysicsObject& so : objects_)
                if (so.name == ob.name) {
                    auto it = I.byId.find(so.id);
                    if (it == I.byId.end()) continue;
                    int b = it->second.body;
                    PolicyProbe::Thing th{ob.name, {}};
                    for (int i = 0; i < 3; i++) th.pose[i] = (float)d->xpos[3 * b + i];
                    for (int i = 0; i < 4; i++) th.pose[3 + i] = (float)d->xquat[4 * b + i];
                    pr.objects.push_back(th);
                    break;
                }
    }
    rt.polCount++;
    rt.polTime = d->time;
    for (const auto& [a, ctrl] : rt.polIdle) d->ctrl[a] = ctrl;
    for (int k = 0; k < n; k++) {
        int a = rt.polAct[k];
        const policy::Policy::Group& g = P.groups[rt.polGroup[k]];
        float lim = g.torqueLimit[k - g.start];
        float q = (float)d->qpos[rt.polQ[k]], qd = (float)d->qvel[rt.polD[k]];
        if (rt.polKind[k] != 0) {  // a servo of the group's kind: its own gains (as training made them)
            d->ctrl[a] = rt.polTarget[k];
            continue;
        }
        float tau = g.type == policy::Act::Position ? g.kp * (rt.polTarget[k] - q) - g.kd * qd
                    : g.type == policy::Act::Velocity ? g.kv * (rt.polTarget[k] - qd)
                                                      : rt.polTarget[k];
        float gear = (float)m->actuator_gear[6 * a];
        if (std::fabs(gear) < 1e-9f) gear = 1.0f;
        float u = std::clamp(tau, -lim, lim) / gear;
        if (m->actuator_ctrllimited[a]) u = std::clamp(u, (float)m->actuator_ctrlrange[2 * a], (float)m->actuator_ctrlrange[2 * a + 1]);
        d->ctrl[a] = u;
    }
}

bool PhysicsWorld::setRobotPolicy(uint32_t id, const std::string& path, std::string* error) {
    RobotDesc* rd = findRobot(id);
    if (!rd) return false;
    Impl& I = *impl_;
    if (!path.empty()) {
        std::string err;
        I.policyCache.erase(path);  // (re-read: the file may have been exported again)
        I.policyErrors.erase(path);
        std::shared_ptr<const policy::Policy> P = policy::load(path, err);
        if (!P) {
            if (error) *error = err;
            return false;
        }
        I.policyCache[path] = P;
        for (int k = 0; k < P->numActions; k++) rd->initPose[P->joints[k]] = P->defaultPos[k];
        // the objects it was trained with (a cube to climb...): added where they were from the robot, unless the
        // scene already has one of that name (then that one is used, wherever it is)
        glm::quat ry = glm::angleAxis(rd->yaw, glm::vec3(0, 0, 1));
        glm::vec3 place = rd->position, yawAxis(0, 0, 1);
        for (const policy::Policy::Object& ob : P->objects) {
            bool have = false;
            for (const PhysicsObject& x : objects_) have |= x.name == ob.name;
            if (have) continue;
            PhysicsObject o;
            o.name = ob.name;
            o.shape = ob.shape == "sphere" ? ShapeType::Sphere : ob.shape == "cylinder" ? ShapeType::Cylinder
                      : ob.shape == "capsule" ? ShapeType::Capsule : ShapeType::Box;
            if (o.shape == ShapeType::Box) o.size = glm::vec3(ob.halfSize[0], ob.halfSize[1], ob.halfSize[2]);
            else if (o.shape == ShapeType::Sphere) o.size = glm::vec3(ob.halfSize[0]);
            else o.size = glm::vec3(ob.halfSize[0], ob.halfSize[0], ob.halfSize[1]);
            o.type = ob.fixed ? BodyType::Static : BodyType::Dynamic;
            o.mass = ob.mass;
            o.friction = ob.friction;
            o.color = glm::vec3(ob.color[0], ob.color[1], ob.color[2]);
            o.position = place + ry * glm::vec3(ob.pos[0], ob.pos[1], 0.0f) + glm::vec3(0, 0, ob.pos[2]);
            o.rotation = ry * glm::angleAxis(glm::radians(ob.yawDeg), yawAxis);
            addObject(o);
        }
    }
    for (auto& rt : I.robots)
        if (rt.info.id == id) rt.polBound = false;
    rd->policy = path;
    rd->command = glm::vec3(0.0f);
    dirty_ = true;
    return true;
}

std::shared_ptr<const policy::Policy> PhysicsWorld::robotPolicy(uint32_t id) const {
    for (const auto& rt : impl_->robots)
        if (rt.info.id == id) return rt.pol;
    return nullptr;
}

std::string PhysicsWorld::robotPolicyError(uint32_t id) const {
    for (const auto& rt : impl_->robots)
        if (rt.info.id == id) return rt.polError;
    return "";
}

bool PhysicsWorld::robotBase(uint32_t id, glm::vec3& pos, glm::quat& rot, glm::vec3* linVel, glm::vec3* angVel) const {
    const Impl& I = *impl_;
    if (!I.d) return false;
    for (const auto& rt : I.robots) {
        if (rt.info.id != id || rt.rootFree.empty() || rt.rootFree[0] < 0) continue;
        const mjtNum* q = I.d->qpos + rt.rootFree[0];
        pos = glm::vec3((float)q[0], (float)q[1], (float)q[2]);
        rot = glm::normalize(glm::quat((float)q[3], (float)q[4], (float)q[5], (float)q[6]));
        int dof = -1;
        for (const RobotJoint& j : rt.info.joints)
            if (j.type == mjJNT_FREE && j.qpos == rt.rootFree[0]) dof = j.dof;
        if (dof >= 0) {
            const mjtNum* v = I.d->qvel + dof;
            if (linVel) quatRotateInverse(q + 3, v, &linVel->x);
            if (angVel) *angVel = glm::vec3((float)v[3], (float)v[4], (float)v[5]);
        }
        return true;
    }
    return false;
}

bool PhysicsWorld::robotPolicyProbe(uint32_t id, PolicyProbe& out) const {
    for (const auto& rt : impl_->robots)
        if (rt.info.id == id && rt.pol && rt.probe.steps > 0) {
            out = rt.probe;
            return true;
        }
    return false;
}

void PhysicsWorld::removeRobot(uint32_t id) {
    if (grabId_ == kGrabRobot) endGrab();
    robots_.erase(std::remove_if(robots_.begin(), robots_.end(), [&](const RobotDesc& r) { return r.id == id; }), robots_.end());
    dirty_ = true;
}

uint32_t PhysicsWorld::addRobotCopy(RobotDesc rd) {
    rd.id = nextRobotId_++;
    rd.transient = false;
    rd.command = glm::vec3(0.0f);
    for (int n = 2;; n++) {  // "go2", "go2 (2)", "go2 (3)"...
        bool taken = false;
        for (const RobotDesc& x : robots_) taken |= x.name == rd.name;
        if (!taken) break;
        size_t p = rd.name.rfind(" (");
        if (p != std::string::npos && rd.name.back() == ')') rd.name.resize(p);
        rd.name += " (" + std::to_string(n) + ")";
    }
    robots_.push_back(rd);
    dirty_ = true;
    return rd.id;
}

RobotDesc* PhysicsWorld::findRobot(uint32_t id) {
    for (RobotDesc& r : robots_)
        if (r.id == id) return &r;
    return nullptr;
}

const RobotInfo* PhysicsWorld::robotInfo(uint32_t id) const {
    for (const auto& rt : impl_->robots)
        if (rt.info.id == id) return &rt.info;
    return nullptr;
}

float PhysicsWorld::jointPosition(const RobotJoint& j) const {
    const Impl& I = *impl_;
    if (!I.d || j.qpos < 0 || j.qpos >= I.m->nq) return 0.0f;
    return (float)I.d->qpos[j.qpos];
}

float PhysicsWorld::jointVelocity(const RobotJoint& j) const {
    const Impl& I = *impl_;
    if (!I.d || j.dof < 0 || j.dof >= I.m->nv) return 0.0f;
    return (float)I.d->qvel[j.dof];
}

float PhysicsWorld::actuatorForce(int index) const {
    const Impl& I = *impl_;
    if (!I.d || index < 0 || index >= I.m->nu) return 0.0f;
    return (float)I.d->actuator_force[index];
}

int PhysicsWorld::sensorValues(const RobotSensor& s, float* out, int maxCount) const {
    const Impl& I = *impl_;
    if (!I.d || s.adr < 0 || s.adr + s.dim > I.m->nsensordata) return 0;
    int n = std::min(s.dim, maxCount);
    for (int k = 0; k < n; k++) out[k] = (float)I.d->sensordata[s.adr + k];
    return n;
}

void PhysicsWorld::resetRobotPose(uint32_t id) {
    Impl& I = *impl_;
    if (!I.m) return;
    for (auto& rt : I.robots) {
        if (rt.info.id != id) continue;
        rt.polTime = -1.0;  // the policy starts over
        const RobotDesc* rd = findRobot(id);
        for (size_t i = 0; i < rt.info.joints.size(); i++) {
            const RobotJoint& j = rt.info.joints[i];
            int nq = j.type == mjJNT_FREE ? 7 : j.type == mjJNT_BALL ? 4 : 1;
            int nv = j.type == mjJNT_FREE ? 6 : j.type == mjJNT_BALL ? 3 : 1;
            for (int k = 0; k < nq; k++) I.d->qpos[j.qpos + k] = I.m->qpos0[j.qpos + k];  // (free joints: the placement)
            if ((j.type == mjJNT_HINGE || j.type == mjJNT_SLIDE) && rd) {  // the starting pose
                auto ip = rd->initPose.find(j.name);
                I.d->qpos[j.qpos] = ip != rd->initPose.end() ? ip->second : rt.defaultQ[i];
            }
            for (int k = 0; k < nv; k++) I.d->qvel[j.dof + k] = 0.0;
        }
    }
    mj_forward(I.m, I.d);
}

void PhysicsWorld::beginGrabBody(int body, const glm::vec3& worldPoint) {
    Impl& I = *impl_;
    if (!simulating() || !I.m || body <= 0 || body >= I.m->nbody) return;
    grabId_ = kGrabRobot;
    grabBody_ = body;
    const char* nm = mj_id2name(I.m, mjOBJ_BODY, body);
    grabBodyName_ = nm ? nm : "";
    grabLocal_ = rotateT(I.d->xmat + 9 * body, worldPoint - v3(I.d->xpos + 3 * body));
    grabTarget_ = worldPoint;
}

bool PhysicsWorld::geomPose(int geom, glm::mat4& out) const {
    const Impl& I = *impl_;
    if (!I.d || geom < 0 || geom >= I.m->ngeom) return false;
    const mjtNum* x = I.d->geom_xmat + 9 * geom;
    const mjtNum* p = I.d->geom_xpos + 3 * geom;
    out = glm::mat4(glm::vec4((float)x[0], (float)x[3], (float)x[6], 0.0f), glm::vec4((float)x[1], (float)x[4], (float)x[7], 0.0f),
                    glm::vec4((float)x[2], (float)x[5], (float)x[8], 0.0f), glm::vec4((float)p[0], (float)p[1], (float)p[2], 1.0f));
    return true;
}

void PhysicsWorld::collisionGeoms(std::vector<CollisionGeom>& out) const {
    out.clear();
    const Impl& I = *impl_;
    const mjModel* m = I.m;
    if (!m) return;
    for (int g = 0; g < m->ngeom; g++) {
        if (m->geom_contype[g] == 0 && m->geom_conaffinity[g] == 0) continue;
        if (m->geom_type[g] == mjGEOM_PLANE || (I.walkerBody >= 0 && m->geom_bodyid[g] == I.walkerBody)) continue;
        out.push_back({g, m->geom_type[g] == mjGEOM_MESH});
    }
}

bool PhysicsWorld::geomWire(int geom, std::vector<glm::vec3>& S) const {
    const mjModel* m = impl_->m;
    S.clear();
    if (!m || geom < 0 || geom >= m->ngeom) return false;
    const mjtNum* sz = m->geom_size + 3 * geom;
    glm::vec3 s((float)sz[0], (float)sz[1], (float)sz[2]);
    const float kPi2 = 6.2831853f;
    auto arc = [&](glm::vec3 c, glm::vec3 u, glm::vec3 v, float a0, float a1, int n) {  // c + u cos a + v sin a
        for (int i = 0; i < n; i++) {
            float x0 = a0 + (a1 - a0) * i / n, x1 = a0 + (a1 - a0) * (i + 1) / n;
            S.push_back(c + u * std::cos(x0) + v * std::sin(x0));
            S.push_back(c + u * std::cos(x1) + v * std::sin(x1));
        }
    };
    const glm::vec3 X(1, 0, 0), Y(0, 1, 0), Z(0, 0, 1);
    switch (m->geom_type[geom]) {
        case mjGEOM_BOX:
            for (int i = 0; i < 8; i++)
                for (int b = 1; b < 8; b <<= 1)
                    if (!(i & b)) {
                        int j = i | b;
                        S.push_back(glm::vec3((i & 1) ? s.x : -s.x, (i & 2) ? s.y : -s.y, (i & 4) ? s.z : -s.z));
                        S.push_back(glm::vec3((j & 1) ? s.x : -s.x, (j & 2) ? s.y : -s.y, (j & 4) ? s.z : -s.z));
                    }
            return true;
        case mjGEOM_SPHERE:
            arc(glm::vec3(0), X * s.x, Y * s.x, 0, kPi2, 32);
            arc(glm::vec3(0), X * s.x, Z * s.x, 0, kPi2, 32);
            arc(glm::vec3(0), Y * s.x, Z * s.x, 0, kPi2, 32);
            return true;
        case mjGEOM_ELLIPSOID:
            arc(glm::vec3(0), X * s.x, Y * s.y, 0, kPi2, 32);
            arc(glm::vec3(0), X * s.x, Z * s.z, 0, kPi2, 32);
            arc(glm::vec3(0), Y * s.y, Z * s.z, 0, kPi2, 32);
            return true;
        case mjGEOM_CAPSULE:
        case mjGEOM_CYLINDER: {
            float r = s.x, h = s.y;
            arc(Z * h, X * r, Y * r, 0, kPi2, 32);
            arc(-Z * h, X * r, Y * r, 0, kPi2, 32);
            for (glm::vec3 d : {X, -X, Y, -Y}) {
                S.push_back(d * r + Z * h);
                S.push_back(d * r - Z * h);
            }
            if (m->geom_type[geom] == mjGEOM_CAPSULE) {  // the rounded ends
                arc(Z * h, X * r, Z * r, 0, kPi2 * 0.5f, 16);
                arc(Z * h, Y * r, Z * r, 0, kPi2 * 0.5f, 16);
                arc(-Z * h, X * r, -Z * r, 0, kPi2 * 0.5f, 16);
                arc(-Z * h, Y * r, -Z * r, 0, kPi2 * 0.5f, 16);
            }
            return true;
        }
        case mjGEOM_MESH: {
            int mesh = m->geom_dataid[geom];
            if (mesh < 0) return false;
            int va = m->mesh_vertadr[mesh];
            std::vector<int> tris;  // vertex indices (relative to the mesh)
            int ga = m->mesh_graphadr[mesh];
            if (ga >= 0) {  // the convex hull: numvert, numface, vert_edgeadr, vert_globalid, edge_localid, face_globalid
                const int* gr = m->mesh_graph + ga;
                int nv = gr[0], nf = gr[1];
                const int* faces = gr + 2 + nv + nv + (nv + 3 * nf);
                tris.assign(faces, faces + 3 * nf);
            } else {
                int fa = m->mesh_faceadr[mesh], fn = m->mesh_facenum[mesh];
                tris.assign(m->mesh_face + 3 * fa, m->mesh_face + 3 * (fa + fn));
            }
            auto vert = [&](int i) {
                const float* p = m->mesh_vert + 3 * (va + i);
                return glm::vec3(p[0], p[1], p[2]);
            };
            // sharp edges only: boundaries and edges between faces more than 20 degrees apart
            std::unordered_map<uint64_t, std::pair<glm::vec3, int>> edges;  // edge -> first face normal, count
            std::vector<std::pair<uint64_t, bool>> order;
            for (size_t t = 0; t + 2 < tris.size(); t += 3) {
                glm::vec3 a = vert(tris[t]), b = vert(tris[t + 1]), c = vert(tris[t + 2]);
                glm::vec3 n = glm::cross(b - a, c - a);
                float l = glm::length(n);
                if (l < 1e-12f) continue;
                n /= l;
                for (int e = 0; e < 3; e++) {
                    int i0 = tris[t + e], i1 = tris[t + (e + 1) % 3];
                    uint64_t key = ((uint64_t)std::min(i0, i1) << 32) | (uint32_t)std::max(i0, i1);
                    auto it = edges.find(key);
                    if (it == edges.end()) {
                        edges.emplace(key, std::make_pair(n, 1));
                        order.push_back({key, true});
                    } else {
                        it->second.second++;
                        if (glm::dot(it->second.first, n) < 0.94f) it->second.second = 1000;  // sharp: keep
                    }
                }
            }
            for (auto& [key, first] : order) {
                const auto& e = edges[key];
                if (e.second != 2) {  // (2 = shared by two faces lying in one plane)
                    S.push_back(vert((int)(key >> 32)));
                    S.push_back(vert((int)(key & 0xFFFFFFFFu)));
                }
            }
            return !S.empty();
        }
        default: return false;
    }
}

const ServoPreset* PhysicsWorld::servoPresetFor(const RobotDesc& rd, const RobotActuator& a) const {
    std::string name = rd.servoPreset;
    if (auto it = rd.jointServo.find(a.name); it != rd.jointServo.end()) name = it->second;
    if (name.empty()) return nullptr;
    for (const ServoPreset& p : servoPresets_)
        if (p.name == name) return &p;
    return nullptr;
}

bool PhysicsWorld::exportRobotModel(const std::string& robotPath, const std::string& outPath, std::string& err) const {
    urdf::setCollisionDetail(settings.collisionDetail);
    g_useUrdfLimits = settings.urdfLimits;
    mjSpec* c = loadRobotSpec(robotPath, err);
    if (!c) return false;
    // the file's own floor and other world geoms go: Electro's ground instead (same friction, softness, height)
    mjsBody* world = mjs_findBody(c, "world");
    std::vector<mjsElement*> drop;
    for (mjsElement* e = mjs_firstChild(world, mjOBJ_GEOM, 0); e; e = mjs_nextChild(world, e, 0)) drop.push_back(e);
    for (mjsElement* e : drop) mjs_delete(c, e);
    if (settings.ground) {
        mjsGeom* g = mjs_addGeom(world, nullptr);
        mjs_setName(g->element, "floor");  // (the trainer looks for its floor by this name)
        g->type = mjGEOM_PLANE;
        g->size[0] = g->size[1] = 0.0, g->size[2] = 1.0;
        g->pos[2] = settings.groundHeight;
        g->friction[0] = std::max(settings.groundFriction, 0.0f), g->friction[1] = 0.005, g->friction[2] = 0.0001;
        g->solref[0] = 0.01, g->solref[1] = 1.0;
        g->solmix = 0.001;
        g->condim = 3;
        const double si[5] = {0.95, 0.99, 0.001, 0.5, 2.0};  // (Electro's default for its own geoms)
        for (int k = 0; k < 5; k++) g->solimp[k] = si[k];
    }
    // Electro's solver. The robot file's own <option> is not used when Electro adds the robot to its scene (only the
    // scene's options count), so the export starts from MuJoCo's defaults too (e.g. the Go2 file's impratio=100 is
    // not what Electro simulates).
    mj_defaultOption(&c->option);
    c->option.timestep = std::clamp(settings.timestep, 0.0005f, 0.02f);
    c->option.gravity[0] = settings.gravity.x, c->option.gravity[1] = settings.gravity.y, c->option.gravity[2] = settings.gravity.z;
    c->option.iterations = std::clamp(settings.iterations, 1, 1000);
    c->option.integrator = mjINT_IMPLICITFAST;
    c->option.cone = mjCONE_ELLIPTIC;
    if (settings.gripAssist && gripContacts(c)) {
        c->option.impratio = std::max(c->option.impratio, 10.0);
        c->option.noslip_iterations = std::max(c->option.noslip_iterations, std::clamp(settings.noslipIterations, 0, 50));
    }
    // asset folders absolute: the file is read from somewhere else
    std::filesystem::path base = std::filesystem::absolute(robotPath).parent_path();
    for (mjString* dir : {c->compiler.meshdir, c->compiler.texturedir}) {
        std::string d = dir ? mjs_getString(dir) : "";
        std::filesystem::path p = d.empty() ? base : std::filesystem::path(d);
        if (p.is_relative()) p = base / p;
        if (dir) mjs_setString(dir, p.lexically_normal().generic_string().c_str());
    }
    mjModel* m = mj_compile(c, nullptr);
    if (!m) {
        err = mjs_getError(c);
        mj_deleteSpec(c);
        return false;
    }
    std::filesystem::create_directories(std::filesystem::path(outPath).parent_path());
    char e[1024] = "";
    bool ok = mj_saveXML(c, outPath.c_str(), e, sizeof(e)) == 0 || e[0] == 0;
    if (!ok) err = e;
    mj_deleteModel(m);
    mj_deleteSpec(c);
    return ok;
}

// ------------------------------------------------------------------ training profiles
namespace {

std::string lowerCase(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

bool hasWord(const std::string& lowered, std::initializer_list<const char*> words) {
    for (const char* w : words)
        if (lowered.find(w) != std::string::npos) return true;
    return false;
}

// Lowest world height of a geom (its local bounding box, rotated).
double geomLowZ(const mjModel* m, const mjData* d, int g) {
    const mjtNum* R = d->geom_xmat + 9 * g;
    const mjtNum* a = m->geom_aabb + 6 * g;  // local centre, half sizes
    return d->geom_xpos[3 * g + 2] + R[6] * a[0] + R[7] * a[1] + R[8] * a[2] -
           (std::fabs(R[6]) * a[3] + std::fabs(R[7]) * a[4] + std::fabs(R[8]) * a[5]);
}

std::string nameOf(const mjModel* m, mjtObj type, int id, const std::string& prefix = "") {
    const char* n = mj_id2name(m, type, id);
    if (!n) return "";
    if (!prefix.empty() && strncmp(n, prefix.c_str(), prefix.size()) == 0) return n + prefix.size();
    return n;
}

// "<geom name>" or "<body>#<k>" (k-th collision shape of its body). collides(g): whether g is a collision shape.
template <class F>
std::string shapeRefOf(const mjModel* m, int g, const std::string& prefix, F collides) {
    std::string gn = nameOf(m, mjOBJ_GEOM, g, prefix);
    if (!gn.empty()) return gn;
    int b = m->geom_bodyid[g], k = 0;
    for (int h = m->body_geomadr[b]; h < g; h++) k += collides(h) ? 1 : 0;
    return nameOf(m, mjOBJ_BODY, b, prefix) + "#" + std::to_string(k);
}

}  // namespace

bool PhysicsWorld::guessProfile(const std::string& path, RobotProfile& P, std::string& err) const {
    urdf::setCollisionDetail(settings.collisionDetail);
    g_useUrdfLimits = settings.urdfLimits;
    std::unordered_map<std::string, float> startPose;
    mjSpec* s = loadRobotSpec(path, err, nullptr, &startPose);
    if (!s) return false;
    mjModel* m = mj_compile(s, nullptr);
    if (!m) {
        err = mjs_getError(s);
        mj_deleteSpec(s);
        return false;
    }
    mjData* d = mj_makeData(m);
    P = RobotProfile();
    auto collides = [&](int g) {
        return (m->geom_contype[g] != 0 || m->geom_conaffinity[g] != 0) && m->geom_type[g] != mjGEOM_PLANE;
    };

    // default pose: the file's first keyframe, else Electro's starting pose (joints at mid-range when their zero is at
    // a limit), else the file's zero pose
    for (int k = 0; k < m->nkey; k++) {
        std::string kn = nameOf(m, mjOBJ_KEY, k);
        if (!kn.empty()) P.keyframes.push_back(kn);
    }
    if (m->nkey > 0) {
        mj_resetDataKeyframe(m, d, 0);
        P.keyframe = nameOf(m, mjOBJ_KEY, 0);
    } else {
        for (int j = 0; j < m->njnt; j++) {
            std::string jn = nameOf(m, mjOBJ_JOINT, j);
            auto it = startPose.find(jn);
            if (it != startPose.end()) d->qpos[m->jnt_qposadr[j]] = it->second;
        }
    }
    mj_kinematics(m, d);
    if (P.keyframe.empty())
        for (int j = 0; j < m->njnt; j++)
            if ((m->jnt_type[j] == mjJNT_HINGE || m->jnt_type[j] == mjJNT_SLIDE) && d->qpos[m->jnt_qposadr[j]] != 0.0)
                P.poseJoints.push_back({nameOf(m, mjOBJ_JOINT, j), (float)d->qpos[m->jnt_qposadr[j]]});

    // the base: the world's child with the most bodies under it
    int root = -1, most = 0;
    for (int b = 1; b < m->nbody; b++) {
        if (m->body_parentid[b] != 0) continue;
        int n = 0;
        for (int c = 1; c < m->nbody; c++) n += m->body_rootid[c] == b;
        if (n > most) most = n, root = b;
    }
    if (root < 0) {
        err = "the robot has no bodies";
        mj_deleteData(d);
        mj_deleteModel(m);
        mj_deleteSpec(s);
        return false;
    }
    P.baseBody = nameOf(m, mjOBJ_BODY, root);
    P.floating = false;
    for (int j = 0; j < m->njnt; j++)
        if (m->jnt_bodyid[j] == root && m->jnt_type[j] == mjJNT_FREE) P.floating = true;
    for (int b = 1; b < m->nbody; b++)
        if (m->body_rootid[b] == root) P.bodies.push_back(nameOf(m, mjOBJ_BODY, b));

    // actuated joints, in actuator order
    std::vector<int> joints;
    for (int a = 0; a < m->nu; a++) {
        int j = m->actuator_trnid[2 * a];
        if (m->actuator_trntype[a] != mjTRN_JOINT || j < 0) continue;
        if (m->jnt_type[j] != mjJNT_HINGE && m->jnt_type[j] != mjJNT_SLIDE) continue;
        if (m->body_rootid[m->jnt_bodyid[j]] != root || std::find(joints.begin(), joints.end(), j) != joints.end()) continue;
        joints.push_back(j);
        P.actuatedJoints.push_back(nameOf(m, mjOBJ_JOINT, j));
    }

    // branches: each body's ancestor right below the base; the lowest point of each branch's collision shapes
    auto branchOf = [&](int b) {
        while (b != root && b > 0 && m->body_parentid[b] != root && m->body_parentid[b] != 0) b = m->body_parentid[b];
        return b;
    };
    std::unordered_map<int, double> branchLow;
    double robotLow = 1e30;
    for (int g = 0; g < m->ngeom; g++) {
        int b = m->geom_bodyid[g];
        if (b == 0 || m->body_rootid[b] != root || !collides(g)) continue;
        double z = geomLowZ(m, d, g);
        robotLow = std::min(robotLow, z);
        int br = branchOf(b);
        auto it = branchLow.find(br);
        if (it == branchLow.end() || z < it->second) branchLow[br] = z;
    }

    // joint groups: wheels and gripper by name; legs: free-moving robots' branches that reach the ground; the rest is
    // the arm (or the upper body of a legged robot)
    std::vector<int> legs, wheels, gripper, rest, legBranches;
    for (int j : joints) {
        std::string n = lowerCase(nameOf(m, mjOBJ_JOINT, j));
        int br = branchOf(m->jnt_bodyid[j]);
        if (m->jnt_type[j] == mjJNT_HINGE && hasWord(n, {"wheel"})) wheels.push_back(j);
        else if (hasWord(n, {"finger", "gripper", "grip", "claw", "jaw", "thumb", "pinch"})) gripper.push_back(j);
        else if (P.floating && br != root && branchLow.count(br) && branchLow[br] - robotLow < 0.04) {
            legs.push_back(j);
            if (std::find(legBranches.begin(), legBranches.end(), br) == legBranches.end()) legBranches.push_back(br);
        } else rest.push_back(j);
    }
    auto addGroup = [&](const char* name, const char* control, const std::vector<int>& js) {
        if (js.empty()) return;
        RobotProfile::Group g;
        g.name = name, g.control = control;
        for (int j : js) g.joints.push_back(nameOf(m, mjOBJ_JOINT, j));
        P.groups.push_back(g);
    };
    addGroup("legs", "position", legs);
    addGroup(legs.empty() ? "arm" : "upper_body", "position", rest);
    addGroup("wheels", "velocity", wheels);
    addGroup("gripper", "gripper", gripper);

    // parts
    bool baseCollides = false;  // (some bases have no collision shape of their own, e.g. the H1's pelvis)
    for (int g = m->body_geomadr[root]; g < m->body_geomadr[root] + m->body_geomnum[root]; g++) baseCollides |= collides(g);
    if (baseCollides) {
        RobotProfile::Part base;
        base.name = "base";
        base.bodies = {P.baseBody};
        P.parts.push_back(base);
    }
    if (!legBranches.empty()) {
        RobotProfile::Part feet, legPart;
        feet.name = "feet", legPart.name = "legs";
        for (int br : legBranches)
            for (int g = 0; g < m->ngeom; g++) {
                int b = m->geom_bodyid[g];
                if (b == 0 || m->body_rootid[b] != root || !collides(g) || branchOf(b) != br) continue;
                if (geomLowZ(m, d, g) - branchLow[br] < 0.015) feet.geoms.push_back(shapeRefOf(m, g, "", collides));
            }
        for (int b = 1; b < m->nbody; b++)
            if (b != root && m->body_rootid[b] == root &&
                std::find(legBranches.begin(), legBranches.end(), branchOf(b)) != legBranches.end())
                legPart.bodies.push_back(nameOf(m, mjOBJ_BODY, b));
        legPart.exclude = {"feet"};
        P.parts.push_back(feet);
        P.parts.push_back(legPart);
    }
    if (!wheels.empty()) {
        RobotProfile::Part wp;
        wp.name = "wheels";
        for (int j : wheels) wp.bodies.push_back(nameOf(m, mjOBJ_BODY, m->jnt_bodyid[j]));
        P.parts.push_back(wp);
    }
    auto depth = [&](int b) {
        int n = 0;
        while (b > 0) b = m->body_parentid[b], n++;
        return n;
    };
    int hand = -1;
    if (!gripper.empty()) {
        RobotProfile::Part fingers;
        fingers.name = "fingers";
        for (int b = 1; b < m->nbody; b++) {
            bool under = false;  // the body of a gripper joint, or below one
            for (int j : gripper)
                for (int c = b; c > 0 && !under; c = m->body_parentid[c]) under = c == m->jnt_bodyid[j];
            if (under) fingers.bodies.push_back(nameOf(m, mjOBJ_BODY, b));
        }
        hand = m->body_parentid[m->jnt_bodyid[gripper.front()]];
        P.parts.push_back(fingers);
    } else if (!rest.empty() && legs.empty()) {  // an arm without a gripper: its deepest body
        for (int b = 1; b < m->nbody; b++) {
            if (m->body_rootid[b] != root) continue;
            bool onArm = false;
            for (int j : rest) onArm |= branchOf(b) == branchOf(m->jnt_bodyid[j]);
            if (onArm && (hand < 0 || depth(b) > depth(hand))) hand = b;
        }
    }
    if (hand > 0) {
        RobotProfile::Part hp;
        hp.name = "hand";
        hp.bodies = {nameOf(m, mjOBJ_BODY, hand)};
        P.parts.push_back(hp);
    }
    mj_deleteData(d);
    mj_deleteModel(m);
    mj_deleteSpec(s);
    return true;
}

// Whether a geom of the current model is a collision shape as the file made it (Electro may switch a robot's
// collisions off: the profile still names its shapes).
static bool originalCollision(const mjModel* m, const std::vector<int>& type0, const std::vector<int>& aff0, int g) {
    if (m->geom_type[g] == mjGEOM_PLANE) return false;
    if ((int)type0.size() == m->ngeom) return type0[g] != 0 || aff0[g] != 0;
    return m->geom_contype[g] != 0 || m->geom_conaffinity[g] != 0;
}

std::string PhysicsWorld::shapeRef(int g, std::string* body) const {
    const Impl& I = *impl_;
    const mjModel* m = I.m;
    if (!m || g < 0 || g >= m->ngeom || g >= (int)I.geomRobot.size() || !I.geomRobot[g]) return "";
    auto collides = [&](int h) { return originalCollision(m, I.geomType0, I.geomAff0, h); };
    if (!collides(g)) return "";
    std::string prefix = robotPrefix(I.geomRobot[g]);
    if (body) *body = nameOf(m, mjOBJ_BODY, m->geom_bodyid[g], prefix);
    return shapeRefOf(m, g, prefix, collides);
}

void PhysicsWorld::profileShapes(uint32_t robotId, const RobotProfile::Part& part, std::vector<int>& out) const {
    out.clear();
    const Impl& I = *impl_;
    const mjModel* m = I.m;
    if (!m || (int)I.geomRobot.size() != m->ngeom) return;
    std::string prefix = robotPrefix(robotId);
    auto collides = [&](int h) { return originalCollision(m, I.geomType0, I.geomAff0, h); };
    std::regex bodyRe, geomRe;
    bool useBodyRe = false, useGeomRe = false;
    try {
        if (!part.bodiesPattern.empty()) bodyRe = std::regex(part.bodiesPattern), useBodyRe = true;
        if (!part.geomsPattern.empty()) geomRe = std::regex(part.geomsPattern), useGeomRe = true;
    } catch (const std::regex_error&) {
    }
    for (int g = 0; g < m->ngeom; g++) {
        if (I.geomRobot[g] != robotId || !collides(g)) continue;
        std::string bn = nameOf(m, mjOBJ_BODY, m->geom_bodyid[g], prefix);
        std::string ref = shapeRefOf(m, g, prefix, collides);
        bool in = std::find(part.bodies.begin(), part.bodies.end(), bn) != part.bodies.end() ||
                  std::find(part.geoms.begin(), part.geoms.end(), ref) != part.geoms.end() ||
                  (useBodyRe && std::regex_search(bn, bodyRe)) ||
                  (useGeomRe && std::regex_search(nameOf(m, mjOBJ_GEOM, g, prefix), geomRe));
        if (in) out.push_back(g);
    }
}

int PhysicsWorld::pickShape(const glm::vec3& origin, const glm::vec3& dir, uint32_t robotId) {
    RayHit h;
    if (!raycast(origin, dir, 5000.0f, h) || h.robotId != robotId || h.geom < 0) return -1;
    const Impl& I = *impl_;
    const mjModel* m = I.m;
    const mjData* d = I.d;
    auto collides = [&](int g) { return originalCollision(m, I.geomType0, I.geomAff0, g); };
    if (collides(h.geom)) return h.geom;
    int b = m->geom_bodyid[h.geom], best = -1;
    double bestD = 1e30;
    for (int g = m->body_geomadr[b]; g < m->body_geomadr[b] + m->body_geomnum[b]; g++) {
        if (!collides(g)) continue;
        const mjtNum* R = d->geom_xmat + 9 * g;
        const mjtNum* a = m->geom_aabb + 6 * g;
        double rel[3] = {h.point.x - d->geom_xpos[3 * g], h.point.y - d->geom_xpos[3 * g + 1], h.point.z - d->geom_xpos[3 * g + 2]};
        double dist2 = 0.0;
        for (int k = 0; k < 3; k++) {  // distance from the point to the shape's box, in the shape's frame
            double local = R[k] * rel[0] + R[3 + k] * rel[1] + R[6 + k] * rel[2] - a[k];
            double out = std::max(std::fabs(local) - a[3 + k], 0.0);
            dist2 += out * out;
        }
        if (dist2 < bestD) bestD = dist2, best = g;
    }
    return best;
}

float RobotActuator::maxForce() const {
    if (forceLimited) return std::max(std::fabs(forceLo), std::fabs(forceHi));
    if (kind == ActuatorKind::Motor && limited) return std::max(std::fabs(lo), std::fabs(hi)) * std::fabs(gear);
    return 0.0f;
}

std::string PhysicsWorld::geomLabel(int g) const {
    const Impl& I = *impl_;
    const mjModel* m = I.m;
    if (!m || g < 0 || g >= m->ngeom) return "something";
    if (g == I.groundGeom) return "the floor";
    if (g >= I.sceneGeomBegin && g < I.sceneGeomEnd) return "the scene";
    if (g < (int)I.geomObject.size() && I.geomObject[g]) {
        const PhysicsObject* o = lookup(I.geomObject[g]);
        return o ? o->name : "an object";
    }
    if (g < (int)I.geomRobot.size() && I.geomRobot[g]) {
        uint32_t rid = I.geomRobot[g];
        std::string robot = "a robot";
        for (const RobotDesc& r : robots_)
            if (r.id == rid) robot = r.name;
        const char* bn = mj_id2name(m, mjOBJ_BODY, m->geom_bodyid[g]);
        std::string body = bn ? bn : "";
        size_t slash = body.find('/');
        if (slash != std::string::npos) body = body.substr(slash + 1);
        return body.empty() ? robot : robot + ": " + body;
    }
    return "something";
}

void PhysicsWorld::contacts(std::vector<ContactInfo>& out) const {
    out.clear();
    const Impl& I = *impl_;
    const mjModel* m = I.m;
    const mjData* d = I.d;
    if (!m || !d || !simulating()) return;
    auto pointVel = [&](int b, const mjtNum* p) {  // world velocity of the point p moving with body b
        if (b <= 0) return glm::dvec3(0.0);
        mjtNum v[6];
        mj_objectVelocity(m, d, mjOBJ_XBODY, b, v, 0);
        const mjtNum* o = d->xpos + 3 * b;
        glm::dvec3 w(v[0], v[1], v[2]), lin(v[3], v[4], v[5]), r(p[0] - o[0], p[1] - o[1], p[2] - o[2]);
        return lin + glm::cross(w, r);
    };
    for (int i = 0; i < d->ncon; i++) {
        const mjContact& c = d->contact[i];
        if (c.geom[0] < 0 || c.geom[1] < 0 || c.exclude) continue;
        mjtNum f[6];
        mj_contactForce(m, d, i, f);
        ContactInfo ci;
        ci.pos = glm::vec3((float)c.pos[0], (float)c.pos[1], (float)c.pos[2]);
        ci.normal = glm::vec3((float)c.frame[0], (float)c.frame[1], (float)c.frame[2]);
        ci.force = (float)std::fabs(f[0]);
        ci.friction = (float)std::sqrt(f[1] * f[1] + f[2] * f[2]);
        ci.depth = (float)std::max(0.0, -c.dist);
        ci.geomA = c.geom[0], ci.geomB = c.geom[1];
        ci.bodyA = m->geom_bodyid[ci.geomA], ci.bodyB = m->geom_bodyid[ci.geomB];
        auto ours = [&](int g, uint32_t& obj, uint32_t& rob) {
            obj = g < (int)I.geomObject.size() ? I.geomObject[g] : 0;
            rob = g < (int)I.geomRobot.size() ? I.geomRobot[g] : 0;
        };
        ours(ci.geomA, ci.objectA, ci.robotA);
        ours(ci.geomB, ci.objectB, ci.robotB);
        glm::dvec3 rel = pointVel(ci.bodyB, c.pos) - pointVel(ci.bodyA, c.pos), n(ci.normal);
        ci.slip = (float)glm::length(rel - n * glm::dot(rel, n));
        out.push_back(ci);
    }
}

bool PhysicsWorld::jointLimitActive(const RobotJoint& j) const {
    const Impl& I = *impl_;
    const mjData* d = I.d;
    if (!I.m || !d || j.qpos < 0) return false;
    for (int i = 0; i < d->nefc; i++)
        if (d->efc_type[i] == mjCNSTR_LIMIT_JOINT && I.m->jnt_qposadr[d->efc_id[i]] == j.qpos && d->efc_force[i] > 1e-6) return true;
    return false;
}

void PhysicsWorld::health(std::vector<PhysicsIssue>& out) const {
    out.clear();
    const Impl& I = *impl_;
    const mjModel* m = I.m;
    const mjData* d = I.d;
    if (!m || !d || !simulating()) return;
    char buf[256];
    auto robotName = [&](uint32_t id) {
        for (const RobotDesc& r : robots_)
            if (r.id == id) return r.name;
        return std::string("robot");
    };
    // ---- unstable: the solver gave up (MuJoCo reset the state) or something moves absurdly fast
    {
        int bad = d->warning[mjWARN_BADQACC].number;
        static int seen = 0;  // (counts only grow until a reset)
        if (bad < seen) seen = 0;
        if (bad > seen) {
            seen = bad;
            out.push_back({PhysicsIssue::Unstable, "Simulation unstable: the solver failed and the motion was reset. Try a higher "
                                                   "solver rate, fewer overlapping parts, or lighter servo gains."});
        }
        double fastest = 0.0;
        int fastBody = -1;
        for (int b = 1; b < m->nbody; b++) {
            mjtNum v[6];
            mj_objectVelocity(m, d, mjOBJ_XBODY, b, v, 0);
            double s = std::sqrt(v[3] * v[3] + v[4] * v[4] + v[5] * v[5]);
            if (!(s == s)) s = 1e9;  // NaN
            if (s > fastest) fastest = s, fastBody = b;
        }
        if (fastest > 60.0 && fastBody > 0) {
            int g = m->body_geomnum[fastBody] > 0 ? m->body_geomadr[fastBody] : -1;
            snprintf(buf, sizeof(buf), "Simulation unstable: %s is moving at %.0f m/s (energy is rising).",
                     g >= 0 ? geomLabel(g).c_str() : "a part", fastest);
            PhysicsIssue is{PhysicsIssue::Unstable, buf};
            if (g >= 0 && g < (int)I.geomObject.size()) is.object = I.geomObject[g];
            if (g >= 0 && g < (int)I.geomRobot.size()) is.robot = I.geomRobot[g];
            out.push_back(is);
        }
    }
    // ---- contacts: overlaps, and held objects slipping
    std::vector<ContactInfo> cs;
    contacts(cs);
    std::unordered_map<uint64_t, float> overlap;  // geom pair -> deepest
    std::unordered_map<uint64_t, size_t> pairAt;
    for (size_t i = 0; i < cs.size(); i++) {
        const ContactInfo& c = cs[i];
        if (c.depth < 0.006f) continue;
        uint64_t key = ((uint64_t)std::min(c.bodyA, c.bodyB) << 32) | (uint32_t)std::max(c.bodyA, c.bodyB);
        if (c.depth > overlap[key]) overlap[key] = c.depth, pairAt[key] = i;
    }
    for (auto& [key, depth] : overlap) {
        const ContactInfo& c = cs[pairAt[key]];
        snprintf(buf, sizeof(buf), "%s sinks into %s by %.0f mm.", geomLabel(c.geomA).c_str(), geomLabel(c.geomB).c_str(), depth * 1000.0f);
        PhysicsIssue is{PhysicsIssue::Overlap, buf, c.objectA ? c.objectA : c.objectB, c.robotA ? c.robotA : c.robotB};
        out.push_back(is);
    }
    struct Held {
        int robotContacts = 0;
        bool resting = false;  // also on the floor / scene / another object: not lifted
        float slip = 0.0f;
        uint32_t robot = 0;
    };
    std::unordered_map<uint32_t, Held> held;
    for (const ContactInfo& c : cs)
        for (int side = 0; side < 2; side++) {
            uint32_t obj = side ? c.objectB : c.objectA, otherRobot = side ? c.robotA : c.robotB;
            uint32_t otherObj = side ? c.objectA : c.objectB;
            if (!obj) continue;
            Held& h = held[obj];
            if (otherRobot) {
                h.robotContacts++, h.robot = otherRobot;
                h.slip = std::max(h.slip, c.slip);
            } else if (!otherObj || otherObj != obj) h.resting = true;
        }
    for (auto& [obj, h] : held) {
        if (h.robotContacts < 2 || h.resting || h.slip < 0.02f) continue;
        const PhysicsObject* o = lookup(obj);
        snprintf(buf, sizeof(buf), "%s is slipping in %s's grip (%.0f cm/s). More grip force, friction or Grip assist help.",
                 o ? o->name.c_str() : "An object", robotName(h.robot).c_str(), h.slip * 100.0f);
        out.push_back({PhysicsIssue::Slipping, buf, obj, h.robot});
    }
    // ---- robots: joints pressed against their limits, servos that cannot get there, motors at full force
    auto touching = [&](int body) {  // something touches this body or a part below it
        for (const ContactInfo& c : cs)
            for (int b : {c.bodyA, c.bodyB})
                for (int x = b; x > 0; x = m->body_parentid[x])
                    if (x == body) return true;
        return false;
    };
    for (const auto& rt : I.robots) {
        if (rt.pol) continue;  // (a trained policy drives it: its motors are meant to work hard)
        std::string rn = robotName(rt.info.id);
        for (size_t k = 0; k < rt.info.joints.size(); k++) {
            const RobotJoint& j = rt.info.joints[k];
            if (j.type < 2 || !jointLimitActive(j)) continue;
            float q = (float)d->qpos[j.qpos];
            bool commanded = false;  // (a servo sent there on purpose: resting on the end of its travel is fine)
            for (const RobotActuator& a : rt.info.actuators)
                if (a.joint == (int)k && a.kind == ActuatorKind::Position)
                    commanded |= std::fabs(d->ctrl[a.index] - q) < (j.type == 3 ? 0.02 : 0.002);
            if (commanded) continue;
            snprintf(buf, sizeof(buf), j.type == 3 ? "%s: joint '%s' is forced against its limit (%.0f deg)."
                                                   : "%s: joint '%s' is forced against its limit (%.0f mm).",
                     rn.c_str(), j.name.c_str(), std::round(j.type == 3 ? q * 57.2958f : q * 1000.0f) + 0.0f);  // (no "-0")
            out.push_back({PhysicsIssue::JointLimit, buf, 0, rt.info.id});
        }
        for (const RobotActuator& a : rt.info.actuators) {
            float f = (float)std::fabs(d->actuator_force[a.index]), fmax = a.maxForce();
            if (fmax > 0.0f && f >= 0.98f * fmax) {
                snprintf(buf, sizeof(buf), "%s: '%s' is at its maximum force (%.1f of %.1f). It may be too weak for the load.",
                         rn.c_str(), a.name.c_str(), f, fmax);
                out.push_back({PhysicsIssue::ForceLimit, buf, 0, rt.info.id});
            }
            if (a.kind != ActuatorKind::Position || a.joint < 0) continue;
            const RobotJoint& j = rt.info.joints[a.joint];
            double err = d->ctrl[a.index] - d->qpos[j.qpos], vel = d->qvel[j.dof];
            bool hinge = j.type == 3;
            if (std::fabs(err) < (hinge ? 0.09 : 0.008) || std::fabs(vel) > (hinge ? 0.05 : 0.005)) continue;
            // (pressing on something is not a fault: a gripper closing on an object. Checked from the joint's parent, so
            // a finger coupled to its twin (mimic) counts the twin's contacts too)
            int jb = m->jnt_bodyid[rt.jointIds[a.joint]];
            if (touching(m->body_parentid[jb] > 0 ? m->body_parentid[jb] : jb)) continue;
            snprintf(buf, sizeof(buf), hinge ? "%s: joint '%s' can't reach its target (%.0f deg short): too weak for the load, "
                                               "or blocked by its limit."
                                             : "%s: joint '%s' can't reach its target (%.0f mm short): too weak for the load, "
                                               "or blocked by its limit.",
                     rn.c_str(), j.name.c_str(), hinge ? std::fabs(err) * 57.2958 : std::fabs(err) * 1000.0);
            out.push_back({PhysicsIssue::ServoBlocked, buf, 0, rt.info.id});
        }
    }
}

bool PhysicsWorld::textureRGBA(int tex, int& w, int& h, std::vector<uint8_t>& rgba) const {
    const mjModel* m = impl_->m;
    if (!m || tex < 0 || tex >= m->ntex || m->tex_type[tex] != mjTEXTURE_2D) return false;
    w = m->tex_width[tex];
    h = m->tex_height[tex];
    int nc = m->tex_nchannel[tex];
    if (w <= 0 || h <= 0 || nc < 1) return false;
    const mjtByte* src = m->tex_data + m->tex_adr[tex];
    rgba.resize((size_t)w * h * 4);
    for (size_t i = 0; i < (size_t)w * h; i++) {
        const mjtByte* p = src + i * nc;
        uint8_t* q = &rgba[i * 4];
        q[0] = p[0];
        q[1] = nc > 1 ? p[1] : p[0];
        q[2] = nc > 2 ? p[2] : p[0];
        q[3] = nc > 3 ? p[3] : 255;
    }
    return true;
}

// Smooth normals with hard edges kept, like Blender's "Smooth by Angle": each triangle corner averages the normals
// of the triangles around that point (corners welded by position) that are within `crease` of its own triangle, each
// weighted by its angle at that corner. Averaging every triangle (what MuJoCo does for files without normals) bends
// the normals of flat faces toward the faces across a hard CAD edge: dark gradients and blotches, worst on the long
// thin triangles of CAD exports. `c` holds 3 corners per triangle; returns 3 normals per triangle.
static std::vector<glm::vec3> smoothMeshNormals(const std::vector<glm::vec3>& c, float creaseDeg) {
    size_t nf = c.size() / 3;
    std::vector<glm::vec3> fnrm(nf), out(c.size());
    std::vector<float> ang(c.size(), 0.0f);
    glm::vec3 lo(1e30f), hi(-1e30f);
    for (const glm::vec3& p : c) lo = glm::min(lo, p), hi = glm::max(hi, p);
    for (size_t f = 0; f < nf; f++) {
        const glm::vec3* t = &c[3 * f];
        glm::vec3 n = glm::cross(t[1] - t[0], t[2] - t[0]);
        float l = glm::length(n);
        fnrm[f] = l > 1e-20f ? n / l : glm::vec3(0.0f);
        if (l <= 1e-20f) continue;  // (degenerate: takes no part in the averages)
        for (int k = 0; k < 3; k++) {
            glm::vec3 a = t[(k + 1) % 3] - t[k], b = t[(k + 2) % 3] - t[k];
            float la = glm::length(a), lb = glm::length(b);
            ang[3 * f + k] = la > 0 && lb > 0 ? std::acos(std::clamp(glm::dot(a, b) / (la * lb), -1.0f, 1.0f)) : 0.0f;
        }
    }
    // weld corners by position (a grid of 1e-5 of the mesh size; MuJoCo's own vertex merge already joins most)
    float cell = std::max(glm::length(hi - lo) * 1e-5f, 1e-9f);
    std::unordered_map<uint64_t, std::vector<uint32_t>> at;
    at.reserve(c.size());
    auto key = [&](const glm::vec3& p) {
        glm::ivec3 q = glm::ivec3(glm::floor((p - lo) / cell + 0.5f));
        return ((uint64_t)(uint32_t)q.x * 73856093ull) ^ ((uint64_t)(uint32_t)q.y * 19349663ull << 21) ^ ((uint64_t)(uint32_t)q.z * 83492791ull << 42);
    };
    for (uint32_t i = 0; i < (uint32_t)c.size(); i++) at[key(c[i])].push_back(i);
    float cosCrease = std::cos(glm::radians(creaseDeg));
    for (size_t i = 0; i < c.size(); i++) {
        glm::vec3 own = fnrm[i / 3];
        if (glm::dot(own, own) == 0.0f) {
            out[i] = glm::vec3(0, 0, 1);
            continue;
        }
        glm::vec3 sum(0.0f);
        for (uint32_t j : at[key(c[i])]) {
            const glm::vec3& o = fnrm[j / 3];
            if (glm::dot(o, own) >= cosCrease) sum += o * ang[j];
        }
        float l = glm::length(sum);
        out[i] = l > 1e-12f ? sum / l : own;
    }
    return out;
}

bool PhysicsWorld::geomMesh(int geom, std::vector<float>& P, std::vector<float>& N, std::vector<float>* UV) const {
    const Impl& I = *impl_;
    const mjModel* m = I.m;
    if (!m || geom < 0 || geom >= m->ngeom || m->geom_type[geom] != mjGEOM_MESH) return false;
    int mesh = m->geom_dataid[geom];
    if (mesh < 0) return false;
    int va = m->mesh_vertadr[mesh], fa = m->mesh_faceadr[mesh], fn = m->mesh_facenum[mesh];
    int na = m->mesh_normaladr[mesh], nn = m->mesh_normalnum[mesh];
    P.clear();
    N.clear();
    P.reserve((size_t)fn * 9);
    N.reserve((size_t)fn * 9);
    int ta = m->mesh_texcoordadr[mesh], tn = m->mesh_texcoordnum[mesh];
    bool withUV = UV && ta >= 0 && tn > 0 && m->mesh_facetexcoord;
    if (UV) UV->clear();
    std::vector<glm::vec3> corners((size_t)fn * 3);
    for (int f = 0; f < fn; f++) {
        const int* vi = m->mesh_face + 3 * (fa + f);
        for (int k = 0; k < 3; k++) {
            const float* v = m->mesh_vert + 3 * (va + vi[k]);
            corners[3 * f + k] = glm::vec3(v[0], v[1], v[2]);
        }
    }
    // Electro's own smooth-by-angle normals (30 degrees, Blender's default), even when the file has normals: robot
    // files' normals are usually smoothed across hard edges too (Menagerie's Go2: dark smears around its lettering
    // and dents). BRT_FILE_NORMALS=1 keeps the file's (A/B captures).
    static const bool keepFile = std::getenv("BRT_FILE_NORMALS") != nullptr;
    bool fileNormals = keepFile && nn > 0 && m->mesh_facenormal;
    static const float crease = [] {
        const char* e = std::getenv("BRT_SMOOTH_ANGLE");  // (A/B tests; negative: MuJoCo's normals as they are)
        return e ? (float)std::atof(e) : 30.0f;
    }();
    if (crease < 0.0f) fileNormals = nn > 0 && m->mesh_facenormal;  // (MuJoCo's own, for files without normals)
    std::vector<glm::vec3> smooth;
    if (!fileNormals) smooth = smoothMeshNormals(corners, crease);
    for (int f = 0; f < fn; f++) {
        const glm::vec3* c = &corners[3 * f];
        glm::vec3 fnrm = glm::cross(c[1] - c[0], c[2] - c[0]);
        fnrm = glm::length(fnrm) > 1e-20f ? glm::normalize(fnrm) : glm::vec3(0, 0, 1);
        const int* ni = m->mesh_facenormal ? m->mesh_facenormal + 3 * (fa + f) : nullptr;
        for (int k = 0; k < 3; k++) {
            P.insert(P.end(), {c[k].x, c[k].y, c[k].z});
            glm::vec3 n = fnrm;
            if (!fileNormals) {
                n = smooth[3 * f + k];
            } else if (ni[k] >= 0 && ni[k] < nn) {
                const float* q = m->mesh_normal + 3 * (na + ni[k]);
                glm::vec3 s(q[0], q[1], q[2]);
                if (glm::dot(s, s) > 1e-12f && glm::dot(s, fnrm) > 0.0f) n = glm::normalize(s);  // (flipped ones: flat)
            }
            N.insert(N.end(), {n.x, n.y, n.z});
            if (withUV) {
                int ti = m->mesh_facetexcoord[3 * (fa + f) + k];
                const float* t = ti >= 0 && ti < tn ? m->mesh_texcoord + 2 * (ta + ti) : nullptr;
                UV->insert(UV->end(), {t ? t[0] : 0.0f, t ? t[1] : 0.0f});
            }
        }
    }
    return !P.empty();
}

// Maps the robots of a freshly compiled model: their bodies, joints, motors, sensors and visual parts.
void PhysicsWorld::mapRobots() {
    Impl& I = *impl_;
    const mjModel* m = I.m;
    I.robots.clear();
    I.geomRobot.assign(m->ngeom, 0);
    I.geomFric0.resize(m->ngeom);
    I.geomTc0.resize(m->ngeom);
    I.geomWidth0.resize(m->ngeom);
    I.geomType0.resize(m->ngeom);
    I.geomAff0.resize(m->ngeom);
    for (int g = 0; g < m->ngeom; g++) {
        I.geomFric0[g] = (float)m->geom_friction[3 * g];
        I.geomTc0[g] = (float)m->geom_solref[2 * g];
        I.geomWidth0[g] = (float)m->geom_solimp[mjNIMP * g + 2];
        I.geomType0[g] = m->geom_contype[g];
        I.geomAff0[g] = m->geom_conaffinity[g];
    }
    robotVisuals_.clear();
    std::vector<uint32_t> bodyRobot(m->nbody, 0);
    std::unordered_map<uint32_t, size_t> rtIndex;
    for (const RobotDesc& rd : robots_) {
        std::string prefix = robotPrefix(rd.id);
        Impl::RobotRt rt;
        rt.info.id = rd.id;
        const Impl::RobotJob* job = nullptr;
        for (const auto& j : I.jobRobots)
            if (j.id == rd.id) job = &j;
        glm::mat4 F(1.0f);
        if (job) F = glm::translate(glm::mat4(1.0f), job->pos) * glm::mat4_cast(glm::angleAxis(job->yaw, glm::vec3(0, 0, 1)));
        glm::mat4 Finv = glm::inverse(F);
        for (int b = 1; b < m->nbody; b++) {
            if (m->body_parentid[b] != 0) continue;
            const char* nm = mj_id2name(m, mjOBJ_BODY, b);
            if (!nm || strncmp(nm, prefix.c_str(), prefix.size()) != 0) continue;
            rt.roots.push_back(b);
            int jnt = m->body_jntadr[b];
            bool free = jnt >= 0 && m->jnt_type[jnt] == mjJNT_FREE;
            const mjtNum* p = free ? m->qpos0 + m->jnt_qposadr[jnt] : m->body_pos + 3 * b;
            const mjtNum* q = free ? m->qpos0 + m->jnt_qposadr[jnt] + 3 : m->body_quat + 4 * b;
            glm::mat4 W = glm::translate(glm::mat4(1.0f), glm::vec3((float)p[0], (float)p[1], (float)p[2])) *
                          glm::mat4_cast(glm::quat((float)q[0], (float)q[1], (float)q[2], (float)q[3]));
            rt.rootLocal.push_back(Finv * W);
            rt.rootFree.push_back(free ? m->jnt_qposadr[jnt] : -1);
        }
        if (rt.roots.empty()) continue;  // did not load
        for (int b = 1; b < m->nbody; b++)
            if (std::find(rt.roots.begin(), rt.roots.end(), m->body_rootid[b]) != rt.roots.end()) {
                bodyRobot[b] = rd.id;
                rt.info.bodies++;
                rt.info.mass += (float)m->body_mass[b];
            }
        rtIndex[rd.id] = I.robots.size();
        I.robots.push_back(std::move(rt));
    }
    auto strip = [](const char* nm, const std::string& prefix, const char* fallback, int idx) {
        if (nm && strncmp(nm, prefix.c_str(), prefix.size()) == 0) return std::string(nm + prefix.size());
        if (nm && nm[0]) return std::string(nm);
        return std::string(fallback) + " " + std::to_string(idx);
    };
    // joints
    for (int j = 0; j < m->njnt; j++) {
        uint32_t rid = bodyRobot[m->jnt_bodyid[j]];
        if (!rid) continue;
        Impl::RobotRt& rt = I.robots[rtIndex[rid]];
        RobotJoint rj;
        const char* jn = mj_id2name(m, mjOBJ_JOINT, j);
        rj.name = (!jn || !jn[0]) && m->jnt_type[j] == mjJNT_FREE ? std::string("base") : strip(jn, robotPrefix(rid), "joint", j);
        rj.type = m->jnt_type[j];
        rj.qpos = m->jnt_qposadr[j];
        rj.dof = m->jnt_dofadr[j];
        rj.limited = m->jnt_limited[j] != 0;
        rj.lo = (float)m->jnt_range[2 * j];
        rj.hi = (float)m->jnt_range[2 * j + 1];
        rt.info.joints.push_back(rj);
        rt.jointIds.push_back(j);
        rt.defaultQ.push_back((float)m->qpos0[rj.qpos]);
    }
    // actuators: by name prefix, else through the joint / tendon they drive
    for (int a = 0; a < m->nu; a++) {
        const char* nm = mj_id2name(m, mjOBJ_ACTUATOR, a);
        uint32_t rid = 0;
        for (const auto& rt : I.robots) {
            std::string p = robotPrefix(rt.info.id);
            if (nm && strncmp(nm, p.c_str(), p.size()) == 0) rid = rt.info.id;
        }
        int trn = m->actuator_trnid[2 * a];
        if (!rid && m->actuator_trntype[a] == mjTRN_JOINT && trn >= 0) rid = bodyRobot[m->jnt_bodyid[trn]];
        if (!rid && m->actuator_trntype[a] == mjTRN_TENDON && trn >= 0 && m->tendon_treeid[2 * trn] >= 0)
            rid = bodyRobot[m->tree_bodyadr[m->tendon_treeid[2 * trn]]];
        if (!rid) continue;
        Impl::RobotRt& rt = I.robots[rtIndex[rid]];
        RobotActuator ra;
        ra.name = strip(nm, robotPrefix(rid), "actuator", a);
        ra.index = a;
        ra.limited = m->actuator_ctrllimited[a] != 0;
        if (ra.limited) {
            ra.lo = (float)m->actuator_ctrlrange[2 * a];
            ra.hi = (float)m->actuator_ctrlrange[2 * a + 1];
        }
        const mjtNum* g = m->actuator_gainprm + mjNGAIN * a;
        const mjtNum* bp = m->actuator_biasprm + mjNBIAS * a;
        if (m->actuator_biastype[a] == mjBIAS_AFFINE && bp[1] < 0.0) {
            ra.kind = ActuatorKind::Position;
            ra.kp = (float)g[0];
            ra.kv = (float)-bp[2];
        } else if (m->actuator_biastype[a] == mjBIAS_AFFINE && bp[2] < 0.0) {
            ra.kind = ActuatorKind::Velocity;
            ra.kv = (float)g[0];
        } else if (m->actuator_biastype[a] == mjBIAS_NONE && m->actuator_gaintype[a] == mjGAIN_FIXED) {
            ra.kind = ActuatorKind::Motor;
        }
        if (m->actuator_trntype[a] == mjTRN_JOINT)
            for (size_t k = 0; k < rt.jointIds.size(); k++)
                if (rt.jointIds[k] == trn) ra.joint = (int)k;
        ra.forceLimited = m->actuator_forcelimited[a] != 0;
        if (ra.forceLimited) {
            ra.forceLo = (float)m->actuator_forcerange[2 * a];
            ra.forceHi = (float)m->actuator_forcerange[2 * a + 1];
        }
        ra.gear = (float)m->actuator_gear[6 * a];
        if (ra.joint >= 0) {
            std::lock_guard<std::mutex> lk(g_limitsLock);
            const RobotDesc* rdp = nullptr;
            for (const RobotDesc& r : robots_)
                if (r.id == rid) rdp = &r;
            if (rdp)
                if (auto f = g_urdfLimits.find(rdp->path); f != g_urdfLimits.end())
                    if (auto l = f->second.find(rt.info.joints[ra.joint].name); l != f->second.end())
                        ra.urdfEffort = l->second.effort, ra.urdfVelocity = l->second.velocity;
        }
        rt.info.actuators.push_back(ra);
    }
    // sensors (named ones)
    for (int s = 0; s < m->nsensor; s++) {
        const char* nm = mj_id2name(m, mjOBJ_SENSOR, s);
        for (auto& rt : I.robots) {
            std::string p = robotPrefix(rt.info.id);
            if (!nm || strncmp(nm, p.c_str(), p.size()) != 0) continue;
            RobotSensor rs;
            rs.name = nm + p.size();
            rs.type = m->sensor_type[s];
            rs.adr = m->sensor_adr[s];
            rs.dim = m->sensor_dim[s];
            rt.info.sensors.push_back(rs);
        }
    }
    // visual parts (MuJoCo's visible groups 0-2; collision-only geoms are usually in group 3)
    for (int g = 0; g < m->ngeom; g++) {
        uint32_t rid = bodyRobot[m->geom_bodyid[g]];
        if (!rid) continue;
        I.geomRobot[g] = rid;
        if (m->geom_group[g] > 2) continue;
        int t = m->geom_type[g];
        int kind = t == mjGEOM_BOX ? 0 : t == mjGEOM_SPHERE ? 1 : t == mjGEOM_CAPSULE ? 2 : t == mjGEOM_CYLINDER ? 3
                 : t == mjGEOM_ELLIPSOID ? 4 : t == mjGEOM_MESH ? 5 : -1;
        if (kind < 0) continue;
        int mat = m->geom_matid[g];
        const float* rgba = mat >= 0 ? m->mat_rgba + 4 * mat : m->geom_rgba + 4 * g;
        if (rgba[3] <= 0.01f) continue;
        RobotVisual v;
        v.robotId = rid;
        v.geom = g;
        v.kind = kind;
        v.size = glm::vec3((float)m->geom_size[3 * g], (float)m->geom_size[3 * g + 1], (float)m->geom_size[3 * g + 2]);
        v.color = glm::vec4(rgba[0], rgba[1], rgba[2], 1.0f);
        if (mat >= 0) {
            v.roughness = std::clamp(m->mat_roughness[mat] >= 0.0f ? m->mat_roughness[mat] : 0.5f, 0.05f, 1.0f);
            v.metallic = std::clamp(m->mat_metallic[mat], 0.0f, 1.0f);
            // a 2D base-color texture, used on meshes that have texture coordinates
            int tex = m->mat_texid[mjNTEXROLE * mat + mjTEXROLE_RGB];
            if (tex < 0) tex = m->mat_texid[mjNTEXROLE * mat + mjTEXROLE_RGBA];
            int dataid = m->geom_dataid[g];
            if (tex >= 0 && m->tex_type[tex] == mjTEXTURE_2D && kind == 5 && dataid >= 0 && m->mesh_texcoordadr[dataid] >= 0) {
                v.texture = tex;
                const char* tn = mj_id2name(m, mjOBJ_TEXTURE, tex);
                const RobotDesc* trd = nullptr;
                for (const RobotDesc& r : robots_)
                    if (r.id == rid) trd = &r;
                v.textureKey = hashStr(std::string(trd ? trd->path : "") + "#tex#" + (tn ? strip(tn, robotPrefix(rid), "tex", tex) : std::to_string(tex)));
            }
        }
        if (kind == 5) {
            const char* mn = mj_id2name(m, mjOBJ_MESH, m->geom_dataid[g]);
            const RobotDesc* rd = nullptr;
            for (const RobotDesc& r : robots_)
                if (r.id == rid) rd = &r;
            v.meshKey = hashStr(std::string(rd ? rd->path : "") + "#" + (mn ? strip(mn, robotPrefix(rid), "mesh", 0) : std::to_string(m->geom_dataid[g])));
            if (v.texture >= 0) v.meshKey = hashStr("#textured", v.meshKey ^ v.textureKey);  // (same mesh, other texture: own copy)
        } else {
            uint64_t h = 1469598103934665603ull;
            float k[4] = {(float)kind, v.size.x, v.size.y, v.size.z};
            for (size_t i = 0; i < sizeof(k); i++) h = (h ^ ((const uint8_t*)k)[i]) * 1099511628211ull;
            v.meshKey = h;
        }
        robotVisuals_.push_back(v);
    }
    generation_++;
}

// Robot placement (editor), starting pose and servo gains: applied in place, no recompile.
void PhysicsWorld::applyRobotParams(bool poses) {
    Impl& I = *impl_;
    mjModel* m = I.m;
    mjData* d = I.d;
    // collision settings of each robot's parts, from the values the file compiled to
    if ((int)I.geomFric0.size() == m->ngeom && (int)I.geomRobot.size() == m->ngeom) {
        std::unordered_map<uint32_t, const RobotDesc*> byId;
        for (const RobotDesc& r : robots_) byId[r.id] = &r;
        for (int g = 0; g < m->ngeom; g++) {
            auto it = I.geomRobot[g] ? byId.find(I.geomRobot[g]) : byId.end();
            if (it == byId.end()) continue;
            const RobotDesc& r = *it->second;
            m->geom_friction[3 * g] = I.geomFric0[g] * std::clamp(r.frictionScale, 0.0f, 10.0f);
            float s = std::clamp(r.contactStiffness, 0.01f, 100.0f), tc = I.geomTc0[g];
            // stiffer: a shorter time constant (k = 1/tc^2, negative: k itself) and a thinner soft zone (the depth over
            // which the contact firms up: files with soft feet, e.g. Menagerie's quadrupeds, set it to a few cm)
            m->geom_solref[2 * g] = tc > 0.0f ? tc / std::sqrt(s) : tc * s;
            m->geom_solimp[mjNIMP * g + 2] = std::max(I.geomWidth0[g] / s, 1e-5f);
            uint32_t bits = r.collisionGroups & kAllCollisionGroups;
            bool custom = bits != 1 && bits != 0 && (I.geomType0[g] || I.geomAff0[g]);
            m->geom_contype[g] = custom ? (int)bits : I.geomType0[g];
            m->geom_conaffinity[g] = custom ? (int)bits : I.geomAff0[g];
        }
    }
    for (auto& rt : I.robots) {
        RobotDesc* rd = findRobot(rt.info.id);
        if (!rd) continue;
        for (RobotActuator& a : rt.info.actuators) {
            auto g = rd->gains.find(a.name);
            if (g == rd->gains.end()) continue;
            mjtNum* gp = m->actuator_gainprm + mjNGAIN * a.index;
            mjtNum* bp = m->actuator_biasprm + mjNBIAS * a.index;
            if (a.kind == ActuatorKind::Position) {
                a.kp = std::max(g->second.x, 0.0f);
                a.kv = std::max(g->second.y, 0.0f);
                gp[0] = a.kp, bp[1] = -a.kp, bp[2] = -a.kv;
            } else if (a.kind == ActuatorKind::Velocity) {
                a.kv = std::max(g->second.y, 0.0f);
                gp[0] = a.kv, bp[2] = -a.kv;
            }
        }
        bindPolicy(&rt, *rd);
        // hold targets: a position servo without a command holds the starting pose
        rt.holdTarget.assign(rt.info.actuators.size(), 0.0f);
        for (size_t k = 0; k < rt.info.actuators.size(); k++) {
            const RobotActuator& a = rt.info.actuators[k];
            if (a.kind != ActuatorKind::Position || a.joint < 0) continue;
            const RobotJoint& j = rt.info.joints[a.joint];
            auto ip = rd->initPose.find(j.name);
            rt.holdTarget[k] = ip != rd->initPose.end() ? ip->second : rt.defaultQ[a.joint];
        }
        if (!poses) continue;
        glm::mat4 F = glm::translate(glm::mat4(1.0f), rd->position) * glm::mat4_cast(glm::angleAxis(rd->yaw, glm::vec3(0, 0, 1)));
        for (size_t k = 0; k < rt.roots.size(); k++) {
            glm::mat4 W = F * rt.rootLocal[k];
            glm::vec3 p(W[3]);
            // a policy-driven robot starts standing on its position at the height it was trained at
            if (rt.pol && rt.pol->floating && rt.rootFree[k] >= 0) p.z = rd->position.z + rt.pol->baseHeight + 0.005f;
            glm::quat q = glm::normalize(glm::quat_cast(glm::mat3(W)));
            mjtNum pv[3] = {p.x, p.y, p.z}, qv[4] = {q.w, q.x, q.y, q.z};
            if (rt.rootFree[k] >= 0) {
                int a = rt.rootFree[k];
                for (int i = 0; i < 3; i++) m->qpos0[a + i] = d->qpos[a + i] = pv[i];
                for (int i = 0; i < 4; i++) m->qpos0[a + 3 + i] = d->qpos[a + 3 + i] = qv[i];
            } else {
                int b = rt.roots[k];
                for (int i = 0; i < 3; i++) m->body_pos[3 * b + i] = pv[i];
                for (int i = 0; i < 4; i++) m->body_quat[4 * b + i] = qv[i];
            }
        }
        for (size_t k = 0; k < rt.info.joints.size(); k++) {
            const RobotJoint& j = rt.info.joints[k];
            if (j.type != mjJNT_HINGE && j.type != mjJNT_SLIDE) continue;
            auto ip = rd->initPose.find(j.name);
            float v = ip != rd->initPose.end() ? ip->second : rt.defaultQ[k];
            // (only the state: MuJoCo measures hinge and slide positions from qpos0, so qpos0 keeps the file's value)
            d->qpos[j.qpos] = v;
            d->qvel[j.dof] = 0.0;
        }
    }
}
