// Physics scene persistence: a small line-based text file (objects in their editor poses + world settings).
#include "physics.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

bool PhysicsWorld::save(const std::string& path) const {
    FILE* f = fopen(path.c_str(), "w");
    if (!f) return false;
    const PhysicsSettings& s = settings;
    fprintf(f, "# Electro physics scene v1\n");
    fprintf(f, "world %.9g %.9g %.9g %.9g %.9g %d %d %.9g %d %.9g %d\n", s.gravity.x, s.gravity.y, s.gravity.z, s.timestep,
            s.timeScale, s.iterations, (int)s.ground, s.groundHeight, (int)s.showGround, s.groundFriction, (int)s.sceneCollision);
    fprintf(f, "player %d %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n", (int)s.walker, s.walkerHeight, s.walkerRadius, s.walkerMass,
            s.walkSpeed, s.jumpSpeed, s.pushStrength, s.dragStiffness);
    fprintf(f, "perf %d %.9g\n", (int)s.maxSpeed, s.renderHz);
    fprintf(f, "grip %d %d %.9g\n", (int)s.gripAssist, s.noslipIterations, s.servoSpeed);
    fprintf(f, "coll %d\n", s.collisionDetail);
    fprintf(f, "s2r %d %.9g %.9g\n", (int)s.urdfLimits, s.sensorNoise, s.sensorDelayMs);
    for (const RobotDesc& r : robots_) {
        if (r.transient) continue;
        fprintf(f, "robot %.9g %.9g %.9g %.9g %s\n", r.position.x, r.position.y, r.position.z, r.yaw, r.path.c_str());
        for (auto& [k, v] : r.initPose) fprintf(f, "rpose %.9g %s\n", v, k.c_str());
        for (auto& [k, v] : r.ctrl) fprintf(f, "rctrl %.9g %s\n", v, k.c_str());
        for (auto& [k, v] : r.gains) fprintf(f, "rgain %.9g %.9g %s\n", v.x, v.y, k.c_str());
        if (!r.policy.empty()) fprintf(f, "rpolicy %s\n", r.policy.c_str());
        fprintf(f, "rname %s\n", r.name.c_str());
        if (!r.servoPreset.empty()) fprintf(f, "rservo %s\n", r.servoPreset.c_str());
        for (auto& [k, v] : r.jointServo) fprintf(f, "rjservo %s\t%s\n", k.c_str(), v.c_str());
        if (r.hidden) fprintf(f, "rhidden\n");
        if (!r.folder.empty()) fprintf(f, "rfolder %s\n", r.folder.c_str());
        if (r.collisionGroups != 1 || r.contactStiffness != 1.0f || r.frictionScale != 1.0f)
            fprintf(f, "rcoll %u %.9g %.9g\n", r.collisionGroups, r.contactStiffness, r.frictionScale);
    }
    for (const PhysicsObject& o : objects_) {
        glm::quat q = glm::normalize(o.rotation);
        fprintf(f, "object %u %u %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %d %.9g %.9g %.9g %.9g %.9g %s\n",
                (unsigned)o.shape, (unsigned)o.type, o.size.x, o.size.y, o.size.z, o.position.x, o.position.y, o.position.z, q.w,
                q.x, q.y, q.z, o.initialVelocity.x, o.initialVelocity.y, o.initialVelocity.z, o.mass, o.friction, o.bounciness,
                o.damping, (int)o.collide, o.color.r, o.color.g, o.color.b, o.roughness, o.metallic, o.name.c_str());
        if (o.hidden) fprintf(f, "ohidden\n");
        if (!o.folder.empty()) fprintf(f, "ofolder %s\n", o.folder.c_str());
        if (o.collisionGroups != 1 || o.contactStiffness != 1.0f || o.spinFriction != 0.0f || o.rollingFriction != 0.0f)
            fprintf(f, "ocoll %u %.9g %.9g %.9g\n", o.collisionGroups, o.contactStiffness, o.spinFriction, o.rollingFriction);
        if (o.shape == ShapeType::Gear) {
            // (ids are renumbered on load: the partner is saved as its position in the list, 1-based)
            unsigned partner = 0;
            for (size_t k = 0; k < objects_.size(); k++)
                if (o.gear.meshWith && objects_[k].id == o.gear.meshWith) partner = (unsigned)k + 1;
            const GearParams& g = o.gear;
            fprintf(f, "gear %d %.9g %.9g %.9g %.9g %.9g %u %.9g %u %.9g %.9g %u\n", g.teeth, g.module, g.thickness, g.pressureAngle,
                    g.bore, g.backlash, (unsigned)g.axle, g.axleFriction, (unsigned)g.motor, g.motorRpm, g.motorTorque, partner);
        }
    }
    fclose(f);
    return true;
}

bool PhysicsWorld::load(const std::string& path) {
    std::ifstream in(path);
    if (!in) return false;
    std::vector<PhysicsObject> objs;
    std::vector<RobotDesc> robs;
    PhysicsSettings s = settings;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        if (tag == "world") {
            int ground = 1, show = 1, scene = 1;
            ls >> s.gravity.x >> s.gravity.y >> s.gravity.z >> s.timestep >> s.timeScale >> s.iterations >> ground >>
                s.groundHeight >> show >> s.groundFriction >> scene;
            s.ground = ground != 0;
            s.showGround = show != 0;
            s.sceneCollision = scene != 0;
        } else if (tag == "player") {
            int walker = 1;
            ls >> walker >> s.walkerHeight >> s.walkerRadius >> s.walkerMass >> s.walkSpeed >> s.jumpSpeed >> s.pushStrength >>
                s.dragStiffness;
            s.walker = walker != 0;
        } else if (tag == "robot") {
            RobotDesc r;
            ls >> r.position.x >> r.position.y >> r.position.z >> r.yaw;
            std::getline(ls >> std::ws, r.path);
            if (!r.path.empty()) robs.push_back(r);
        } else if (tag == "rservo" && !robs.empty()) {
            std::getline(ls >> std::ws, robs.back().servoPreset);
        } else if (tag == "rjservo" && !robs.empty()) {
            std::string rest;
            std::getline(ls >> std::ws, rest);
            size_t tab = rest.find('\t');
            if (tab != std::string::npos) robs.back().jointServo[rest.substr(0, tab)] = rest.substr(tab + 1);
        } else if (tag == "rname" && !robs.empty()) {
            std::getline(ls >> std::ws, robs.back().name);
        } else if (tag == "rhidden" && !robs.empty()) {
            robs.back().hidden = true;
        } else if (tag == "rfolder" && !robs.empty()) {
            std::getline(ls >> std::ws, robs.back().folder);
        } else if (tag == "ofolder" && !objs.empty()) {
            std::getline(ls >> std::ws, objs.back().folder);
        } else if (tag == "ocoll" && !objs.empty()) {
            PhysicsObject& o = objs.back();
            ls >> o.collisionGroups >> o.contactStiffness >> o.spinFriction >> o.rollingFriction;
            if (!(o.collisionGroups & kAllCollisionGroups)) o.collisionGroups = 1;
        } else if (tag == "rcoll" && !robs.empty()) {
            RobotDesc& r = robs.back();
            ls >> r.collisionGroups >> r.contactStiffness >> r.frictionScale;
            if (!(r.collisionGroups & kAllCollisionGroups)) r.collisionGroups = 1;
        } else if (tag == "ohidden" && !objs.empty()) {
            objs.back().hidden = true;
        } else if (tag == "rpolicy" && !robs.empty()) {
            std::getline(ls >> std::ws, robs.back().policy);
        } else if ((tag == "rpose" || tag == "rctrl" || tag == "rgain") && !robs.empty()) {
            float a = 0, b = 0;
            ls >> a;
            if (tag == "rgain") ls >> b;
            std::string name;
            std::getline(ls >> std::ws, name);
            if (tag == "rpose") robs.back().initPose[name] = a;
            else if (tag == "rctrl") robs.back().ctrl[name] = a;
            else robs.back().gains[name] = glm::vec2(a, b);
        } else if (tag == "s2r") {
            int lim = 1;
            ls >> lim >> s.sensorNoise >> s.sensorDelayMs;
            s.urdfLimits = lim != 0;
        } else if (tag == "coll") {
            ls >> s.collisionDetail;
        } else if (tag == "grip") {
            int on = 1;
            ls >> on >> s.noslipIterations;
            if (!(ls >> s.servoSpeed)) s.servoSpeed = 1.0f;
            s.gripAssist = on != 0;
        } else if (tag == "perf") {
            int ms = 0;
            ls >> ms >> s.renderHz;
            s.maxSpeed = ms != 0;
        } else if (tag == "gear" && !objs.empty() && objs.back().shape == ShapeType::Gear) {
            GearParams g;
            unsigned axle = 0, motor = 0, partner = 0;
            ls >> g.teeth >> g.module >> g.thickness >> g.pressureAngle >> g.bore >> g.backlash >> axle >> g.axleFriction >> motor >>
                g.motorRpm >> g.motorTorque >> partner;
            if (!ls) continue;
            g.axle = (GearAxle)std::min(axle, 1u);
            g.motor = (GearMotor)std::min(motor, 2u);
            g.meshWith = partner;  // = the partner's new id (objects are numbered 1, 2, ... in file order)
            gearClamp(g);
            objs.back().gear = g;
        } else if (tag == "object") {
            PhysicsObject o;
            unsigned shape = 0, type = 0;
            int collide = 1;
            ls >> shape >> type >> o.size.x >> o.size.y >> o.size.z >> o.position.x >> o.position.y >> o.position.z >>
                o.rotation.w >> o.rotation.x >> o.rotation.y >> o.rotation.z >> o.initialVelocity.x >> o.initialVelocity.y >>
                o.initialVelocity.z >> o.mass >> o.friction >> o.bounciness >> o.damping >> collide >> o.color.r >> o.color.g >>
                o.color.b >> o.roughness >> o.metallic;
            if (!ls) continue;
            std::getline(ls >> std::ws, o.name);
            o.shape = (ShapeType)std::min(shape, 4u);
            o.type = (BodyType)std::min(type, 2u);
            o.collide = collide != 0;
            objs.push_back(o);
        }
    }
    reset();
    settings = s;
    objects_.clear();
    indexDirty_ = true;
    nextId_ = 1;
    for (PhysicsObject& o : objs) {
        o.id = nextId_++;
        if (o.name.empty()) o.name = std::string(shapeName(o.shape)) + "." + std::to_string(o.id);
        objects_.push_back(o);
    }
    robots_.clear();
    for (const RobotDesc& r : robs) {
        uint32_t id = addRobot(r.path, r.position);
        if (RobotDesc* d = findRobot(id)) {
            d->position = r.position;  // (as saved: addRobot may have lifted it)
            d->yaw = r.yaw;
            d->initPose = r.initPose;
            d->ctrl = r.ctrl;
            d->gains = r.gains;
            d->policy = r.policy;
            d->hidden = r.hidden;
            d->folder = r.folder;
            d->servoPreset = r.servoPreset;
            d->jointServo = r.jointServo;
            d->collisionGroups = r.collisionGroups;
            d->contactStiffness = r.contactStiffness;
            d->frictionScale = r.frictionScale;
            if (!r.name.empty()) d->name = r.name;
        }
    }
    dirty_ = true;
    return true;
}
