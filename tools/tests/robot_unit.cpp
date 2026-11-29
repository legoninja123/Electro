#include "physics.h"

#include <cmath>
#include <cstdio>

static int fails = 0;
#define CHECK(c, ...)                     \
    do {                                  \
        if (!(c)) {                       \
            printf("FAIL: " __VA_ARGS__); \
            printf("\n");                 \
            fails++;                      \
        }                                 \
    } while (0)

int main() {
    const std::string models = "E:/blender_rt/third_party/mujoco/model/";
    PhysicsWorld w;
    w.settings.walker = false;
    std::string err;
    uint32_t hum = w.addRobot(models + "humanoid/humanoid.xml", glm::vec3(0, 0, 0), &err);
    CHECK(hum, "humanoid load: %s", err.c_str());
    uint32_t car = w.addRobot(models + "car/car.xml", glm::vec3(3, 0, 0), &err);
    CHECK(car, "car load: %s", err.c_str());
    CHECK(!w.addRobot("E:/nope.xml", glm::vec3(0), &err), "bad path accepted");
    w.changed();
    w.update(0.0f);
    w.waitIdle();
    const RobotInfo* hi = w.robotInfo(hum);
    const RobotInfo* ci = w.robotInfo(car);
    CHECK(hi && ci, "no robot info (error: %s)", w.error().c_str());
    if (!hi || !ci) return 1;
    printf("humanoid: %d bodies %.1f kg, %zu joints, %zu actuators, %zu sensors, name '%s'\n", hi->bodies, hi->mass, hi->joints.size(),
           hi->actuators.size(), hi->sensors.size(), w.findRobot(hum)->name.c_str());
    printf("car: %d bodies, %zu joints, %zu actuators (%s, %s)\n", ci->bodies, ci->joints.size(), ci->actuators.size(),
           ci->actuators.size() ? ci->actuators[0].name.c_str() : "-", ci->actuators.size() ? actuatorKindName(ci->actuators[0].kind) : "-");
    printf("visual parts: %zu\n", w.robotVisuals().size());
    CHECK(hi->actuators.size() == 21, "humanoid actuators %zu", hi->actuators.size());
    CHECK(!w.robotVisuals().empty(), "no visuals");
    // placement: move the humanoid in the editor (patched in place)
    glm::mat4 g0, g1;
    int someGeom = -1;
    for (const RobotVisual& v : w.robotVisuals())
        if (v.robotId == hum) someGeom = v.geom;
    w.geomPose(someGeom, g0);
    w.findRobot(hum)->position = glm::vec3(0, 2, 0);
    w.changed();
    w.update(0.0f);
    w.geomPose(someGeom, g1);
    CHECK(std::fabs(g1[3].y - g0[3].y - 2.0f) < 1e-3f, "robot did not move: %.3f -> %.3f", g0[3].y, g1[3].y);
    CHECK(!w.compiling(), "moving a robot recompiled");
    // starting pose of a hinge
    const RobotJoint* knee = nullptr;
    for (const RobotJoint& j : hi->joints)
        if (j.name == "knee_right") knee = &j;
    CHECK(knee, "no knee_right");
    if (knee) {
        w.findRobot(hum)->initPose["knee_right"] = -1.0f;
        w.changed();
        w.update(0.0f);
        CHECK(std::fabs(w.jointPosition(*knee) + 1.0f) < 1e-4f, "init pose not applied: %f", w.jointPosition(*knee));
    }
    // play: the car drives forward with its motor command
    glm::mat4 c0, c1;
    int carGeom = -1;
    for (const RobotVisual& v : w.robotVisuals())
        if (v.robotId == car) carGeom = v.geom;
    w.play();
    w.waitIdle();
    w.geomPose(carGeom, c0);
    for (const RobotActuator& a : w.robotInfo(car)->actuators) w.findRobot(car)->ctrl[a.name] = a.name == "forward" ? 1.0f : 0.0f;
    for (int i = 0; i < 180; i++) w.update(1.0f / 60.0f);
    w.geomPose(carGeom, c1);
    float moved = glm::length(glm::vec3(c1[3]) - glm::vec3(c0[3]));
    printf("car moved %.2f m in 3 s\n", moved);
    CHECK(moved > 0.2f, "car did not drive");
    // a live structural edit keeps the robots' motion
    float k0 = knee ? w.jointPosition(*w.robotInfo(hum)->joints.data()) : 0.0f;
    w.add(ShapeType::Box, glm::vec3(5, 5, 1));
    w.changed();
    w.update(0.0f);
    w.waitIdle();
    float k1 = w.jointPosition(*w.robotInfo(hum)->joints.data());
    CHECK(std::fabs(k1 - k0) < 1e-3f, "robot state reset by a recompile (%f -> %f)", k0, k1);
    // grab a robot part
    RayHit h;
    glm::mat4 tg;
    w.geomPose(someGeom, tg);
    bool hit = w.raycast(glm::vec3(tg[3]) + glm::vec3(0, 0, 3), glm::vec3(0, 0, -1), 20.0f, h);
    CHECK(hit && h.robotId == hum && h.body > 0, "ray did not hit the humanoid (hit=%d robot=%u)", hit, h.robotId);
    if (hit && h.robotId) {
        w.beginGrabBody(h.body, h.point);
        w.grabTarget(h.point + glm::vec3(0, 0, 1.5f));
        for (int i = 0; i < 120; i++) w.update(1.0f / 60.0f);
        glm::vec3 gp = w.grabPoint();
        printf("grabbed part: %.2f -> %.2f m high\n", h.point.z, gp.z);
        CHECK(gp.z > h.point.z + 0.5f, "grab did not lift the robot");
        w.endGrab();
    }
    std::vector<float> P, N;
    bool anyMesh = false;
    for (const RobotVisual& v : w.robotVisuals())
        if (v.kind == 5) anyMesh |= w.geomMesh(v.geom, P, N);
    printf("errors: '%s'\n", w.error().c_str());
    printf(fails ? "%d FAILURES\n" : "all robot checks passed\n", fails);
    return fails ? 1 : 0;
}
