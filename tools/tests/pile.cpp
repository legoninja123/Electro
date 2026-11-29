#include "physics.h"
#include <cmath>
#include <cstdio>
int main(int argc, char** argv) {
    for (int sl = 0; sl < 2; sl++) {
        PhysicsWorld w;
        w.settings.walker = false;
        w.settings.sleep = sl == 1;
        int n = 400, side = 20;
        for (int k = 0; k < n; k++) {
            uint32_t id = w.add(ShapeType::Box, glm::vec3((k % side - side * 0.5f) * 0.3f, (k / side - side * 0.5f) * 0.3f, 1.0f + 0.25f * (k % 7)));
            w.find(id)->size = glm::vec3(0.1f);
        }
        w.changed();
        w.play();
        w.waitIdle();
        float maxz = 0;
        double ms = 0;
        for (int f = 0; f < 360; f++) {
            w.update(1.0f / 60.0f);
            ms += w.stepMs();
            for (auto& o : w.objects()) {
                glm::vec3 p; glm::quat q; w.pose(o.id, p, q);
                if (p.z > maxz) { maxz = p.z; if (p.z > 3.0f) printf("  frame %d obj %u z=%.2f\n", f, o.id, p.z); }
            }
            if (f % 60 == 59) printf("sleep=%d t=%.0fs physics %.2f ms/frame maxz so far %.2f\n", sl, (f + 1) / 60.0, ms / 60, maxz), ms = 0;
        }
    }
}
