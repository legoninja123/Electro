// Gears driving each other through real tooth contacts (no ratio constraint): speed ratios, direction, gear
// trains, torque drive, a loose gear falling flat, meshing placement and save / load.
#include "physics.h"

#include <cmath>
#include <cstdio>
#include <vector>

static int fails = 0;
#define CHECK(c, ...)                     \
    do {                                  \
        if (!(c)) {                       \
            printf("FAIL: " __VA_ARGS__); \
            printf("\n");                 \
            fails++;                      \
        }                                 \
    } while (0)

static void start(PhysicsWorld& w) {
    w.changed();
    w.update(0.0f);
    w.waitIdle();
    w.play();
    w.waitIdle();
}

// Runs `seconds` of simulation; averages the rpm of the gears over the second half.
static std::vector<double> run(PhysicsWorld& w, const std::vector<uint32_t>& ids, float seconds, float* maxAbs = nullptr) {
    int frames = (int)(seconds * 60.0f);
    std::vector<double> sum(ids.size(), 0.0);
    int n = 0;
    float mx = 0.0f;
    for (int f = 0; f < frames; f++) {
        w.update(1.0f / 60.0f);
        for (size_t k = 0; k < ids.size(); k++) mx = std::max(mx, std::fabs(w.gearRpm(ids[k])));
        if (f >= frames / 2) {
            for (size_t k = 0; k < ids.size(); k++) sum[k] += w.gearRpm(ids[k]);
            n++;
        }
    }
    for (double& s : sum) s /= std::max(n, 1);
    if (maxAbs) *maxAbs = mx;
    return sum;
}

int main() {
    // ---- 1. 20 teeth driving 40 teeth at 60 rpm, with a load (bearing friction) on the driven gear
    {
        PhysicsWorld w;
        w.settings.walker = false;
        w.settings.ground = false;
        uint32_t a = w.add(ShapeType::Gear, glm::vec3(0, 0, 1));
        w.find(a)->gear.motor = GearMotor::Speed;
        w.find(a)->gear.motorRpm = 60.0f;
        w.find(a)->gear.motorTorque = 40.0f;
        uint32_t b = w.addMeshingGear(a, 40, 0.3f);
        CHECK(b, "addMeshingGear failed");
        w.find(b)->gear.axleFriction = 2.0f;
        w.changed();
        w.update(0.0f);
        w.waitIdle();
        const PhysicsObject* A = w.find(a);
        const PhysicsObject* B = w.find(b);
        float dist = glm::length(B->position - A->position);
        float want = 0.5f * A->gear.module * 60.0f;
        printf("placement: centre distance %.4f (want %.4f), B at (%.3f %.3f %.3f), sizes %.3f / %.3f, masses %.1f / %.1f kg, safe %.0f rpm\n",
               dist, want, B->position.x, B->position.y, B->position.z, A->size.x, B->size.x, A->mass, B->mass,
               gearSafeRpm(A->gear, w.settings.timestep));
        CHECK(std::fabs(dist - want) < 1e-4f, "centre distance %.5f vs %.5f", dist, want);
        CHECK(std::fabs(B->position.z - 1.0f) < 1e-5f, "B left the plane");
        start(w);
        int c0 = w.contactCount();
        float mx;
        std::vector<double> rpm = run(w, {a, b}, 10.0f, &mx);
        printf("1: A %.2f rpm, B %.2f rpm (ratio %.4f, want -0.5000), contacts at start %d now %d, step %.3f ms, max |rpm| %.1f\n", rpm[0],
               rpm[1], rpm[1] / rpm[0], c0, w.contactCount(), w.stepMs() / std::max(1, w.stepsLastFrame()), mx);
        CHECK(std::fabs(rpm[0] - 60.0) < 3.0, "driver speed %.2f", rpm[0]);
        CHECK(std::fabs(rpm[1] / rpm[0] + 0.5) < 0.01, "ratio %.4f", rpm[1] / rpm[0]);
        CHECK(mx < 200.0f, "speed spike %.1f rpm", mx);
        CHECK(w.error().empty(), "error: %s", w.error().c_str());
        // ---- save / load keeps the gear set and its meshing
        CHECK(w.save("gear_test_save.txt"), "save");
        PhysicsWorld w2;
        CHECK(w2.load("gear_test_save.txt"), "load");
        CHECK(w2.objects().size() == 2, "loaded %zu objects", w2.objects().size());
        if (w2.objects().size() == 2) {
            const PhysicsObject& l0 = w2.objects()[0];
            const PhysicsObject& l1 = w2.objects()[1];
            CHECK(l0.shape == ShapeType::Gear && l1.shape == ShapeType::Gear, "shapes not gears");
            CHECK(l1.gear.teeth == 40 && l1.gear.meshWith == l0.id, "teeth %d meshWith %u (want %u)", l1.gear.teeth, l1.gear.meshWith, l0.id);
            CHECK(l0.gear.motor == GearMotor::Speed && std::fabs(l0.gear.motorRpm - 60.0f) < 1e-4f, "motor not restored");
            CHECK(std::fabs(l1.gear.axleFriction - 2.0f) < 1e-5f, "friction not restored");
            CHECK(glm::length(l1.position - w.find(b)->position) < 1e-4f, "position not restored");
        }
        std::remove("gear_test_save.txt");
    }
    // ---- 2. a train: 20 -> 40 -> 20 (the last one turns like the first), driven at 90 rpm
    {
        PhysicsWorld w;
        w.settings.walker = false;
        w.settings.ground = false;
        uint32_t a = w.add(ShapeType::Gear, glm::vec3(0, 0, 1));
        w.find(a)->gear.motor = GearMotor::Speed;
        w.find(a)->gear.motorRpm = 90.0f;
        uint32_t b = w.addMeshingGear(a, 40, 0.0f);
        uint32_t c = w.addMeshingGear(b, 20, 1.2f);
        start(w);
        std::vector<double> rpm = run(w, {a, b, c}, 8.0f);
        printf("2: train %.2f / %.2f / %.2f rpm (want 90 / -45 / 90)\n", rpm[0], rpm[1], rpm[2]);
        CHECK(std::fabs(rpm[1] / rpm[0] + 0.5) < 0.01, "train ratio b %.4f", rpm[1] / rpm[0]);
        CHECK(std::fabs(rpm[2] / rpm[0] - 1.0) < 0.01, "train ratio c %.4f", rpm[2] / rpm[0]);
    }
    // ---- 3. torque drive: the driven gear speeds up the other way
    {
        PhysicsWorld w;
        w.settings.walker = false;
        w.settings.ground = false;
        uint32_t a = w.add(ShapeType::Gear, glm::vec3(0, 0, 1));
        w.find(a)->gear.motor = GearMotor::Torque;
        w.find(a)->gear.motorTorque = 3.0f;
        uint32_t b = w.addMeshingGear(a, 30, 2.0f);
        start(w);
        std::vector<double> avg = run(w, {a, b}, 3.0f);  // (averaged: an unloaded driven gear rattles in the backlash)
        float ra = (float)avg[0], rb = (float)avg[1];
        printf("3: torque drive, average over 1.5..3 s: A %.2f rpm, B %.2f rpm (ratio %.3f, want %.3f), motor torque %.2f\n", ra, rb, rb / ra,
               -20.0f / 30.0f, w.gearTorque(a));
        CHECK(ra > 5.0f && rb < -3.0f, "torque drive did not turn the gears");
        CHECK(std::fabs(rb / ra + 20.0f / 30.0f) < 0.05f, "torque drive ratio %.3f", rb / ra);
    }
    // ---- 4. not in mesh: a gear out of reach does not turn
    {
        PhysicsWorld w;
        w.settings.walker = false;
        w.settings.ground = false;
        uint32_t a = w.add(ShapeType::Gear, glm::vec3(0, 0, 1));
        w.find(a)->gear.motor = GearMotor::Speed;
        uint32_t b = w.add(ShapeType::Gear, glm::vec3(0.8f, 0, 1));
        start(w);
        std::vector<double> rpm = run(w, {a, b}, 3.0f);
        printf("4: apart: A %.2f rpm, B %.4f rpm\n", rpm[0], rpm[1]);
        CHECK(std::fabs(rpm[1]) < 0.01, "gear out of reach turned: %.4f", rpm[1]);
    }
    // ---- 5. a loose gear (free axle) falls and lies flat on the ground
    {
        PhysicsWorld w;
        w.settings.walker = false;
        uint32_t a = w.add(ShapeType::Gear, glm::vec3(0, 0, 1));
        w.find(a)->gear.axle = GearAxle::Free;
        w.find(a)->rotation = glm::angleAxis(0.3f, glm::vec3(1, 0, 0));
        start(w);
        run(w, {a}, 4.0f);
        glm::vec3 p;
        glm::quat q;
        w.pose(a, p, q);
        glm::vec3 up = q * glm::vec3(0, 0, 1);
        printf("5: loose gear rests at z %.4f (half thickness %.4f), axis z %.3f\n", p.z, 0.5f * w.find(a)->gear.thickness, std::fabs(up.z));
        CHECK(std::fabs(p.z - 0.5f * w.find(a)->gear.thickness) < 0.01f, "rest height %.4f", p.z);
        CHECK(std::fabs(up.z) > 0.99f, "not flat");
    }
    printf(fails ? "%d FAILED\n" : "all gear tests passed\n", fails);
    return fails ? 1 : 0;
}
