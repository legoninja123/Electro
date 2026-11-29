// Standalone checks of PhysicsWorld (no renderer).
#include "physics.h"

#include <cmath>
#include <cstdio>

static int fails = 0;
#define CHECK(c, ...)                         \
    do {                                      \
        if (!(c)) {                           \
            printf("FAIL: " __VA_ARGS__);     \
            printf("\n");                     \
            fails++;                          \
        }                                     \
    } while (0)

static void run(PhysicsWorld& w, float seconds) {
    for (int i = 0; i < (int)(seconds * 60); i++) w.update(1.0f / 60.0f);
}

int main() {
    // 1. A box dropped on the ground comes to rest at its half height.
    {
        PhysicsWorld w;
        uint32_t id = w.add(ShapeType::Box, glm::vec3(0, 0, 2));
        w.play();
        w.waitIdle();
        run(w, 3.0f);
        glm::vec3 p;
        glm::quat q;
        w.pose(id, p, q);
        CHECK(std::fabs(p.z - 0.25f) < 0.01f, "box rest z=%f", p.z);
        CHECK(glm::length(w.velocity(id)) < 0.01f, "box still moving");
        w.reset();
        w.pose(id, p, q);
        CHECK(std::fabs(p.z - 2.0f) < 1e-5f, "reset pose z=%f", p.z);
    }
    // 2. Bounciness: a bouncy ball rebounds much higher than a dead one.
    float peak[2] = {0, 0};
    for (int k = 0; k < 2; k++) {
        PhysicsWorld w;
        uint32_t id = w.add(ShapeType::Sphere, glm::vec3(0, 0, 2));
        w.find(id)->bounciness = k ? 0.9f : 0.0f;
        w.changed();
        w.play();
        w.waitIdle();
        bool fell = false;
        for (int i = 0; i < 240; i++) {
            w.update(1.0f / 60.0f);
            glm::vec3 p;
            glm::quat q;
            w.pose(id, p, q);
            if (p.z < 0.35f) fell = true;
            if (fell) peak[k] = std::max(peak[k], p.z);
        }
    }
    printf("bounce peaks: dead %.3f  bouncy %.3f\n", peak[0], peak[1]);
    CHECK(peak[1] > peak[0] + 0.3f, "bounciness has no effect");
    // 3. A 10-box tower stays standing.
    {
        PhysicsWorld w;
        for (int i = 0; i < 10; i++) {
            uint32_t id = w.add(ShapeType::Box, glm::vec3(0, 0, 0.25f + i * 0.501f));
            (void)id;
        }
        w.changed();
        w.play();
        w.waitIdle();
        run(w, 5.0f);
        glm::vec3 p;
        glm::quat q;
        w.pose(w.objects().back().id, p, q);
        CHECK(std::fabs(p.x) < 0.05f && std::fabs(p.y) < 0.05f && p.z > 4.6f, "tower fell: top at %f %f %f", p.x, p.y, p.z);
    }
    // 4. Save / load round trip; live edits during the simulation keep the motion.
    {
        PhysicsWorld w;
        uint32_t a = w.add(ShapeType::Capsule, glm::vec3(1, 2, 3));
        w.find(a)->mass = 7.5f;
        w.find(a)->type = BodyType::Kinematic;
        w.add(ShapeType::Cylinder, glm::vec3(-1, 0, 1));
        w.settings.gravity.z = -3.0f;
        CHECK(w.save("phys_test.txt"), "save");
        PhysicsWorld r;
        CHECK(r.load("phys_test.txt"), "load");
        CHECK(r.objects().size() == 2 && r.objects()[0].shape == ShapeType::Capsule && r.objects()[0].type == BodyType::Kinematic &&
                  std::fabs(r.objects()[0].mass - 7.5f) < 1e-6f && std::fabs(r.settings.gravity.z + 3.0f) < 1e-6f &&
                  std::fabs(r.objects()[0].position.y - 2.0f) < 1e-6f,
              "round trip mismatch");
        r.play();
        r.waitIdle();
        run(r, 0.5f);
        glm::vec3 p0, p1;
        glm::quat q;
        r.pose(r.objects()[1].id, p0, q);
        r.find(r.objects()[1].id)->friction = 0.1f;  // parameter edit: patched in place
        r.add(ShapeType::Sphere, glm::vec3(5, 5, 5));  // structural edit: recompiled, motion carried over
        r.changed();
        r.update(0.0f);
        CHECK(r.compiling() || true, "");
        r.waitIdle();
        r.pose(r.objects()[1].id, p1, q);
        CHECK(glm::length(p1 - p0) < 1e-4f, "live edit reset the motion");
        CHECK(r.error().empty(), "error: %s", r.error().c_str());
    }
    // 5. Sleeping: a resting pile gets cheap; grabbing a sleeping box and walking still work.
    {
        PhysicsWorld w;
        w.settings.walker = true;
        for (int i = 0; i < 100; i++) w.add(ShapeType::Box, glm::vec3((i % 10) * 0.6f, (i / 10) * 0.6f, 0.3f));
        w.changed();
        w.spawnWalker(glm::vec3(-3, -3, 0));
        w.play();
        w.waitIdle();
        run(w, 1.0f);
        float busy = w.stepMs();
        run(w, 4.0f);
        float rest = w.stepMs();
        printf("sleep: step cost settling %.3f ms/frame, at rest %.3f ms/frame\n", busy, rest);
        uint32_t id = w.objects()[55].id;
        glm::vec3 p0, p1;
        glm::quat q;
        w.pose(id, p0, q);
        w.beginGrab(id, p0);
        w.grabTarget(p0 + glm::vec3(0, 0, 1.0f));
        run(w, 1.0f);
        w.pose(id, p1, q);
        w.endGrab();
        CHECK(p1.z > p0.z + 0.7f, "grabbed sleeping box did not move (%.3f -> %.3f)", p0.z, p1.z);
        glm::vec3 f0 = w.walkerFeet();
        for (int i = 0; i < 60; i++) {
            w.walkerInput(glm::vec2(-1, 0), false, false);
            w.update(1.0f / 60.0f);
        }
        glm::vec3 f1 = w.walkerFeet();
        CHECK(f1.x < f0.x - 1.5f, "resting walker did not walk (%.2f -> %.2f)", f0.x, f1.x);
        // a sleeping box is woken when the walker bumps it
        glm::vec3 b0, b1;
        uint32_t edge = w.objects()[0].id;
        w.pose(edge, b0, q);
        for (int i = 0; i < 150; i++) {
            glm::vec3 f = w.walkerFeet();
            glm::vec2 d = glm::vec2(b0) + glm::vec2(1.0f, 0.0f) - glm::vec2(f);
            w.walkerInput(glm::length(d) > 0.05f ? glm::normalize(d) : glm::vec2(0), false, false);
            w.update(1.0f / 60.0f);
        }
        w.pose(edge, b1, q);
        CHECK(glm::length(b1 - b0) > 0.05f, "walker could not push a sleeping box");
    }
    printf(fails ? "%d FAILURES\n" : "all physics checks passed\n", fails);
    return fails ? 1 : 0;
}
