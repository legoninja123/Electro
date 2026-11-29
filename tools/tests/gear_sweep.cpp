// Geometry check: turn two meshed gears with perfect kinematics (B = -A * zA / zB) and report the deepest
// contact MuJoCo finds. Conjugate involute teeth with backlash should never penetrate.
#include "physics.h"

#include <mujoco/mujoco.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    int zb = argc > 1 ? atoi(argv[1]) : 30;
    float beta = argc > 2 ? (float)atof(argv[2]) : 2.0f;
    float bl = argc > 3 ? (float)atof(argv[3]) : 0.05f;
    double off = argc > 4 ? atof(argv[4]) : 0.0;  // extra turn of A into B (m along the pitch circle)
    PhysicsWorld w;
    w.settings.walker = false;
    w.settings.ground = false;
    w.settings.sleep = false;
    uint32_t a = w.add(ShapeType::Gear, glm::vec3(0, 0, 1));
    w.find(a)->gear.backlash = bl;
    uint32_t b = w.addMeshingGear(a, zb, beta);
    w.find(b)->gear.backlash = bl;
    w.changed();
    w.update(0.0f);
    w.waitIdle();
    std::string xml = w.modelXml();
    char err[1000];
    mjSpec* spec = mj_parseXMLString(xml.c_str(), nullptr, err, sizeof(err));
    if (!spec) {
        printf("parse: %s\n", err);
        return 1;
    }
    mjModel* m = mj_compile(spec, nullptr);
    mjData* d = mj_makeData(m);
    int za = w.find(a)->gear.teeth;
    double worst = 0.0, worstAng = 0.0;
    int worstN = 0;
    for (int i = 0; i <= 2000; i++) {
        double th = 2.0 * 3.14159265 / za * 3.0 * i / 2000.0;  // three tooth pitches of A
        d->qpos[0] = th + off / 0.25;
        d->qpos[1] = -th * za / zb;
        mj_forward(m, d);
        for (int k = 0; k < d->ncon; k++)
            if (d->contact[k].dist < worst) {
                worst = d->contact[k].dist;
                worstAng = th;
                worstN = d->ncon;
            }
    }
    printf("zB %d beta %.2f backlash %.2f: deepest contact %.5f m at A angle %.4f rad (%d contacts there); module %.3f\n", zb, beta, bl,
           worst, worstAng, worstN, w.find(a)->gear.module);
    // the same at the worst angle, listing contacts
    d->qpos[0] = worstAng + off / 0.25;
    d->qpos[1] = -worstAng * za / zb;
    mj_forward(m, d);
    for (int k = 0; k < d->ncon && k < 8; k++) {
        const mjContact& c = d->contact[k];
        printf("  g%d g%d dist %.5f pos (%.4f %.4f) n (%.3f %.3f)\n", c.geom[0], c.geom[1], c.dist, c.pos[0], c.pos[1], c.frame[0], c.frame[1]);
    }
    return 0;
}
