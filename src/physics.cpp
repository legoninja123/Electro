// MuJoCo backend of PhysicsWorld. The scene is described as MJCF (MuJoCo's XML), compiled into an mjModel and
// stepped at a fixed timestep. Every edit recompiles the model (a few ms for hundreds of bodies); during the
// simulation the current motion of every body is carried over to the new model, so objects can be added,
// removed or re-tuned live.
#include "physics.h"

#include <mujoco/mujoco.h>

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cmath>
#include <cstdio>
#include <unordered_map>

const char* shapeName(ShapeType s) {
    switch (s) {
        case ShapeType::Box: return "Box";
        case ShapeType::Sphere: return "Sphere";
        case ShapeType::Capsule: return "Capsule";
        case ShapeType::Cylinder: return "Cylinder";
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
};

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

struct PhysicsWorld::Impl {
    mjModel* m = nullptr;
    mjData* d = nullptr;
    struct Map {
        BodyType type;
        int body = -1, geom = -1, qpos = -1, qvel = -1, mocap = -1;
    };
    std::unordered_map<uint32_t, Map> byId;
    std::vector<uint32_t> geomObject;  // geom id -> object id (0 = not ours)
    int groundGeom = -1;
    int sceneGeomBegin = 0, sceneGeomEnd = 0;  // [begin, end) geom ids of the static scene pieces
    int walkerBody = -1, walkerGeom = -1, wq = -1, wv = -1;
    glm::vec3 walkerCenter0{0.0f};
    uint64_t structKey = 0;

    void release() {
        if (d) mj_deleteData(d);
        if (m) mj_deleteModel(m);
        d = nullptr;
        m = nullptr;
    }
};

PhysicsWorld::PhysicsWorld() : impl_(new Impl) {}
PhysicsWorld::~PhysicsWorld() {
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
    }
    // Pleasant distinct colours (golden-ratio hue walk).
    float h = std::fmod(0.07f + 0.618034f * (float)o.id, 1.0f);
    auto ch = [&](float n) {
        float k = std::fmod(n + h * 6.0f, 6.0f);
        return 0.85f - 0.65f * std::max(0.0f, std::min(std::min(k, 4.0f - k), 1.0f));
    };
    o.color = glm::vec3(ch(5.0f), ch(3.0f), ch(1.0f));
    o.name = fmt("%s.%03u", shapeName(shape), o.id);
    objects_.push_back(o);
    dirty_ = true;
    return o.id;
}

uint32_t PhysicsWorld::duplicate(uint32_t id) {
    PhysicsObject* src = find(id);
    if (!src) return 0;
    PhysicsObject o = *src;
    o.id = nextId_++;
    o.name = fmt("%s.%03u", shapeName(o.shape), o.id);
    glm::vec3 p;
    glm::quat r;
    if (pose(id, p, r)) {
        o.position = p;
        o.rotation = r;
    }
    o.position.z += 2.0f * std::max(o.size.x, std::max(o.size.y, o.size.z)) + 0.05f;
    objects_.push_back(o);
    dirty_ = true;
    return o.id;
}

void PhysicsWorld::remove(uint32_t id) {
    if (grabId_ == id) endGrab();
    objects_.erase(std::remove_if(objects_.begin(), objects_.end(), [&](auto& o) { return o.id == id; }), objects_.end());
    dirty_ = true;
}

void PhysicsWorld::clear() {
    endGrab();
    objects_.clear();
    dirty_ = true;
}

PhysicsObject* PhysicsWorld::find(uint32_t id) {
    for (auto& o : objects_)
        if (o.id == id) return &o;
    return nullptr;
}

// ------------------------------------------------------------------ model
std::string PhysicsWorld::buildXml(bool withWalker) const {
    const PhysicsSettings& s = settings;
    std::string x;
    x += "<mujoco model=\"blender_rt\">\n";
    x += "  <compiler angle=\"radian\" autolimits=\"true\"/>\n";
    x += fmt("  <option timestep=\"%.9g\" gravity=\"%.9g %.9g %.9g\" iterations=\"%d\" integrator=\"implicitfast\" cone=\"elliptic\"/>\n",
             std::clamp(s.timestep, 0.0005f, 0.02f), s.gravity.x, s.gravity.y, s.gravity.z, std::clamp(s.iterations, 1, 1000));
    x += "  <size memory=\"256M\"/>\n";
    x += "  <default><geom condim=\"3\" solimp=\"0.95 0.99 0.001 0.5 2\"/></default>\n";
    x += "  <worldbody>\n";
    if (s.ground)
        x += fmt("    <geom name=\"ground\" type=\"plane\" size=\"0 0 1\" pos=\"0 0 %.9g\" friction=\"%.9g 0.005 0.0001\" "
                 "solref=\"0.01 1\" solmix=\"0.001\"/>\n",
                 s.groundHeight, std::max(s.groundFriction, 0.0f));
    for (const PhysicsObject& o : objects_) {
        std::string size;
        const char* type = "box";
        switch (o.shape) {
            case ShapeType::Box: size = fmt("%.9g %.9g %.9g", std::max(o.size.x, 1e-3f), std::max(o.size.y, 1e-3f), std::max(o.size.z, 1e-3f)); break;
            case ShapeType::Sphere: type = "sphere"; size = fmt("%.9g", std::max(o.size.x, 1e-3f)); break;
            case ShapeType::Capsule: type = "capsule"; size = fmt("%.9g %.9g", std::max(o.size.x, 1e-3f), std::max(o.size.z, 1e-3f)); break;
            case ShapeType::Cylinder: type = "cylinder"; size = fmt("%.9g %.9g", std::max(o.size.x, 1e-3f), std::max(o.size.z, 1e-3f)); break;
        }
        // Bounciness -> contact damping ratio (1 = critically damped, no bounce); stiffer contacts when bouncy.
        float b = std::clamp(o.bounciness, 0.0f, 1.0f);
        std::string geom = fmt("<geom name=\"g%u\" type=\"%s\" size=\"%s\" friction=\"%.9g 0.005 0.0001\" solref=\"%.9g %.9g\"%s",
                               o.id, type, size.c_str(), std::max(o.friction, 0.0f), 0.02f - 0.012f * b, 1.0f - 0.96f * b,
                               o.collide ? "" : " contype=\"0\" conaffinity=\"0\"");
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
                 "<geom name=\"walker\" type=\"capsule\" size=\"%.9g %.9g\" mass=\"%.9g\" priority=\"1\" condim=\"1\" solref=\"0.01 1\"/></body>\n",
                 c.x, c.y, c.z, r, half, std::max(s.walkerMass, 1.0f));
    }
    x += "  </worldbody>\n</mujoco>\n";
    return x;
}

std::string PhysicsWorld::modelXml() const { return buildXml(walkerWanted_ && settings.walker && simulating()); }

bool PhysicsWorld::rebuild(bool keepState) {
    Impl& I = *impl_;
    // ---- carry the motion over
    std::unordered_map<uint32_t, SavedState> saved;
    bool hadWalker = false;
    mjtNum walkerQ[3] = {0, 0, 0}, walkerV[3] = {0, 0, 0};
    double time = 0.0;
    if (keepState && I.m) {
        for (auto& [id, mp] : I.byId) {
            SavedState st{};
            glm::vec3 p;
            glm::quat r;
            if (!pose(id, p, r)) continue;
            st.pos = p;
            st.rot = r;
            st.lin = st.ang = glm::vec3(0.0f);
            if (mp.qvel >= 0) {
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

    bool withWalker = walkerWanted_ && settings.walker && simulating();
    std::string xml = buildXml(withWalker);
    mjModel* m = nullptr;
    std::string failure;
    bool withPieces = settings.sceneCollision && !scenePieces_.empty();
    for (int attempt = 0; attempt < 2 && !m; attempt++) {
        char err[1024] = "";
        mjSpec* spec = mj_parseXMLString(xml.c_str(), nullptr, err, sizeof(err));
        if (!spec) {
            error_ = std::string("Physics model: ") + err;
            fprintf(stderr, "%s\n", error_.c_str());
            return false;
        }
        // Static scene pieces: added through the spec API (far too much data for XML text).
        if (withPieces) {
            mjsBody* world = mjs_findBody(spec, "world");
            char nm[32];
            std::vector<float> v;
            for (size_t i = 0; i < scenePieces_.size(); i++) {
                v.clear();
                for (const glm::vec3& p : scenePieces_[i]) v.insert(v.end(), {p.x, p.y, p.z});
                mjsMesh* mesh = mjs_addMesh(spec, nullptr);
                snprintf(nm, sizeof(nm), "scene%zu", i);
                mjs_setName(mesh->element, nm);
                mjs_setFloat(mesh->uservert, v.data(), (int)v.size());
                mesh->maxhullvert = 64;
                mesh->inertia = mjMESH_INERTIA_SHELL;
                mjsGeom* g = mjs_addGeom(world, nullptr);
                g->type = mjGEOM_MESH;
                mjs_setString(g->meshname, nm);
                g->friction[0] = std::max(settings.groundFriction, 0.0f);
                g->solref[0] = 0.01;
                g->solref[1] = 1.0;
                g->solmix = 0.001;
            }
        }
        auto tc = std::chrono::high_resolution_clock::now();
        m = mj_compile(spec, nullptr);
        compileMs_ = std::chrono::duration<float, std::milli>(std::chrono::high_resolution_clock::now() - tc).count();
        if (!m) {
            failure = mjs_getError(spec);
            fprintf(stderr, "Physics compile: %s\n", failure.c_str());
            withPieces = false;  // retry without the scene geometry
        }
        mj_deleteSpec(spec);
    }
    if (!m) {
        error_ = "Physics compile: " + failure;
        return false;
    }
    error_ = failure.empty() ? "" : "Scene collision disabled: " + failure;
    I.release();
    I.m = m;
    I.d = mj_makeData(m);
    mj_resetData(m, I.d);

    // ---- name -> index maps
    I.byId.clear();
    I.geomObject.assign(m->ngeom, 0);
    char name[32];
    for (const PhysicsObject& o : objects_) {
        Impl::Map mp;
        mp.type = o.type;
        snprintf(name, sizeof(name), "g%u", o.id);
        mp.geom = mj_name2id(m, mjOBJ_GEOM, name);
        if (mp.geom < 0) continue;
        I.geomObject[mp.geom] = o.id;
        mp.body = m->geom_bodyid[mp.geom];
        if (o.type == BodyType::Dynamic) {
            snprintf(name, sizeof(name), "j%u", o.id);
            int j = mj_name2id(m, mjOBJ_JOINT, name);
            mp.qpos = m->jnt_qposadr[j];
            mp.qvel = m->jnt_dofadr[j];
        } else if (o.type == BodyType::Kinematic) {
            mp.mocap = m->body_mocapid[mp.body];
        }
        I.byId[o.id] = mp;
    }
    I.structKey = structureKey(withWalker);
    I.groundGeom = mj_name2id(m, mjOBJ_GEOM, "ground");
    I.sceneGeomBegin = I.sceneGeomEnd = 0;
    if (int first = withPieces ? mj_name2id(m, mjOBJ_MESH, "scene0") : -1; first >= 0) {
        for (int gi = 0; gi < m->ngeom; gi++)
            if (m->geom_type[gi] == mjGEOM_MESH && m->geom_dataid[gi] == first) {
                I.sceneGeomBegin = gi;
                I.sceneGeomEnd = gi + (int)scenePieces_.size();
                break;
            }
    }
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
            if (mp.qpos >= 0) {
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
        } else if (mp.qvel >= 0) {
            mjtNum* v = I.d->qvel + mp.qvel;
            v[0] = o.initialVelocity.x, v[1] = o.initialVelocity.y, v[2] = o.initialVelocity.z;
        }
    }
    if (hadWalker && I.walkerBody >= 0 && !walkerFresh_) {
        for (int k = 0; k < 3; k++) {
            I.d->qpos[I.wq + k] = walkerQ[k];
            I.d->qvel[I.wv + k] = walkerV[k];
        }
    }
    walkerFresh_ = false;
    I.d->time = time;
    mj_forward(m, I.d);
    if (grabId_ && !I.byId.count(grabId_)) grabId_ = 0;
    return true;
}

void PhysicsWorld::ensureModel() {
    if (!dirty_ && impl_->m) return;
    dirty_ = false;
    if (patchModel()) return;
    rebuild(simulating());
}

uint64_t PhysicsWorld::structureKey(bool withWalker) const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void* p, size_t n) {
        for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t*)p)[i]) * 1099511628211ull;
    };
    mix(&withWalker, sizeof(withWalker));
    mix(&settings.ground, sizeof(bool));
    mix(&settings.sceneCollision, sizeof(bool));
    mix(&sceneVersion_, sizeof(sceneVersion_));
    if (withWalker) {
        mix(&walkerSpawn_, 12);
        mix(&settings.walkerHeight, 4);
        mix(&settings.walkerRadius, 4);
        mix(&settings.walkerMass, 4);
    }
    for (const PhysicsObject& o : objects_) {
        mix(&o.id, 4);
        mix(&o.shape, 4);
        mix(&o.type, 4);
        mix(&o.size, 12);
        mix(&o.collide, 1);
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
        m->geom_friction[3 * mp.geom] = std::max(o.friction, 0.0f);
        m->geom_solref[2 * mp.geom] = 0.02f - 0.012f * b;
        m->geom_solref[2 * mp.geom + 1] = 1.0f - 0.96f * b;
        glm::quat q = glm::normalize(o.rotation);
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
    if (massChanged) mj_setConst(m, d);
    mj_forward(m, d);
    return true;
}

// ------------------------------------------------------------------ simulation
void PhysicsWorld::play() {
    if (state_ == SimState::Paused) {
        state_ = SimState::Playing;
        return;
    }
    if (state_ == SimState::Playing) return;
    state_ = SimState::Playing;
    accumulator_ = 0.0;
    jumpCooldown_ = 0.0f;
    dirty_ = false;
    rebuild(false);  // fresh start from the editor poses (and with the walker)
}

void PhysicsWorld::pause() {
    if (state_ == SimState::Playing) state_ = SimState::Paused;
}

void PhysicsWorld::reset() {
    endGrab();
    state_ = SimState::Edit;
    walkerWanted_ = false;
    walkMove_ = glm::vec2(0.0f);
    dirty_ = false;
    rebuild(false);
}

void PhysicsWorld::stepOnce() {
    if (state_ == SimState::Edit) {
        play();
        state_ = SimState::Paused;
    }
    ensureModel();
    if (!impl_->m) return;
    int n = std::max(1, (int)std::lround(kFrame / impl_->m->opt.timestep));
    for (int i = 0; i < n; i++) stepPhysics();
}

void PhysicsWorld::update(float dt) {
    if (simulating()) ensureModel();  // while editing the model is only needed for ray casts (compiled lazily)
    stepsLastFrame_ = 0;
    if (state_ != SimState::Playing || !impl_->m) return;
    double ts = impl_->m->opt.timestep;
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
}

double PhysicsWorld::simTime() const { return impl_->d ? impl_->d->time : 0.0; }
int PhysicsWorld::contactCount() const { return impl_->d ? impl_->d->ncon : 0; }

void PhysicsWorld::applyControls() {
    Impl& I = *impl_;
    mjModel* m = I.m;
    mjData* d = I.d;
    mju_zero(d->xfrc_applied, 6 * m->nbody);

    // ---- mouse grab
    if (grabId_) {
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
    for (const PhysicsObject& o : objects_)
        if (o.id == id) {
            pos = o.position;
            rot = glm::normalize(o.rotation);
            return true;
        }
    return false;
}

glm::vec3 PhysicsWorld::velocity(uint32_t id) const {
    const Impl& I = *impl_;
    if (!simulating() || !I.d) return glm::vec3(0.0f);
    auto it = I.byId.find(id);
    if (it == I.byId.end() || it->second.qvel < 0) return glm::vec3(0.0f);
    return v3(I.d->qvel + it->second.qvel);
}

void PhysicsWorld::setSceneColliders(std::vector<std::vector<glm::vec3>> pieces) {
    scenePieces_ = std::move(pieces);
    sceneVersion_++;
    dirty_ = true;
}

// ------------------------------------------------------------------ queries / interaction
bool PhysicsWorld::raycast(const glm::vec3& origin, const glm::vec3& dir, float maxDist, RayHit& hit) {
    ensureModel();
    Impl& I = *impl_;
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
    hit.ground = geom == I.groundGeom;
    hit.scene = geom >= I.sceneGeomBegin && geom < I.sceneGeomEnd;
    return hit.objectId != 0 || hit.ground || hit.scene;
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
