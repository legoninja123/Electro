// Fits the Linearly Transformed Cosine table (Heitz, Dupuy, Hill, Neubelt 2016) for this renderer's specular BRDF:
// GGX distribution with height-correlated Smith visibility (shaders/lighting.comp), Fresnel = 1 (the Fresnel /
// albedo part comes from the split-sum BRDF table, brdf_lut.comp).
//
//   ltc_fit [out.inc]       -> writes a C array of 64 x 64 x 4 floats (inverse LTC matrix, normalised: m11 = 1)
//                              and prints a validation against brute-force rectangle integration.
//
// Table layout (same as the reference implementation): x = perceptual roughness, y = sqrt(1 - cos(theta_v));
// entry = (a, b, c, d) with  Minv = mat3(vec3(a, 0, b), vec3(0, 1, 0), vec3(c, 0, d))  (GLSL, column major).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>

constexpr int N = 64;
constexpr double PI = 3.14159265358979323846;

struct V3 {
    double x, y, z;
};
V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 operator*(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double len(V3 a) { return std::sqrt(dot(a, a)); }
V3 norm(V3 a) { return a * (1.0 / len(a)); }

// 3x3 matrix, row major m[r][c]
struct M3 {
    double m[3][3];
};
V3 mul(const M3& A, V3 v) {
    return {A.m[0][0] * v.x + A.m[0][1] * v.y + A.m[0][2] * v.z, A.m[1][0] * v.x + A.m[1][1] * v.y + A.m[1][2] * v.z,
            A.m[2][0] * v.x + A.m[2][1] * v.y + A.m[2][2] * v.z};
}
M3 mul(const M3& A, const M3& B) {
    M3 C{};
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            for (int k = 0; k < 3; k++) C.m[r][c] += A.m[r][k] * B.m[k][c];
    return C;
}
double det(const M3& A) {
    const auto& m = A.m;
    return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
           m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}
M3 inverse(const M3& A) {
    const auto& m = A.m;
    double d = det(A);
    M3 I;
    I.m[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / d;
    I.m[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / d;
    I.m[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / d;
    I.m[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / d;
    I.m[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / d;
    I.m[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / d;
    I.m[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / d;
    I.m[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / d;
    I.m[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / d;
    return I;
}

// ---- BRDF: GGX x height-correlated Smith x cos (Fresnel = 1), in the frame N = +z
double D_GGX(double NoH, double a) {
    double a2 = a * a, d = NoH * NoH * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}
double V_Smith(double NoV, double NoL, double a) {
    double a2 = a * a;
    double gv = NoL * std::sqrt(NoV * NoV * (1.0 - a2) + a2), gl = NoV * std::sqrt(NoL * NoL * (1.0 - a2) + a2);
    return 0.5 / std::max(gv + gl, 1e-12);
}
double brdfCos(V3 V, V3 L, double a) {
    if (L.z <= 0.0 || V.z <= 0.0) return 0.0;
    V3 H = norm(V + L);
    return D_GGX(std::max(H.z, 0.0), a) * V_Smith(V.z, L.z, a) * L.z;
}
// GGX importance sampling of L (via H); returns pdf of L
V3 sampleGGX(V3 V, double a, double u1, double u2, double& pdf) {
    double phi = 2.0 * PI * u1;
    double cosT = std::sqrt((1.0 - u2) / (1.0 + (a * a - 1.0) * u2)), sinT = std::sqrt(std::max(0.0, 1.0 - cosT * cosT));
    V3 H{sinT * std::cos(phi), sinT * std::sin(phi), cosT};
    V3 L = H * (2.0 * dot(V, H)) - V;
    double VoH = std::max(dot(V, H), 1e-9);
    pdf = D_GGX(cosT, a) * cosT / (4.0 * VoH);
    return L;
}

// ---- LTC distribution
struct LTC {
    M3 M, Minv;
    double detMinv;
    double eval(V3 L) const {  // D(L)
        V3 Lo = mul(Minv, L);
        double l = len(Lo);
        Lo = Lo * (1.0 / l);
        double D = std::max(Lo.z, 0.0) / PI;
        return D * detMinv / (l * l * l);
    }
    V3 sample(double u1, double u2) const {  // cosine sample, transformed
        double r = std::sqrt(u1), phi = 2.0 * PI * u2;
        V3 Lo{r * std::cos(phi), r * std::sin(phi), std::sqrt(std::max(0.0, 1.0 - u1))};
        return norm(mul(M, Lo));
    }
};
// M = R * S, R columns (X, Y, Z) with Z = average lobe direction; S = [[m11, 0, m13], [0, m22, 0], [0, 0, 1]]
LTC makeLTC(V3 avgDir, double m11, double m22, double m13) {
    V3 Z = avgDir, Y{0, 1, 0}, X = norm(cross(Y, Z));
    M3 R{{{X.x, Y.x, Z.x}, {X.y, Y.y, Z.y}, {X.z, Y.z, Z.z}}};
    M3 S{{{m11, 0, m13}, {0, m22, 0}, {0, 0, 1}}};
    LTC l;
    l.M = mul(R, S);
    l.Minv = inverse(l.M);
    l.detMinv = std::fabs(det(l.Minv));
    return l;
}

double radicalInverse(unsigned i) {
    i = (i << 16u) | (i >> 16u);
    i = ((i & 0x55555555u) << 1u) | ((i & 0xAAAAAAAAu) >> 1u);
    i = ((i & 0x33333333u) << 2u) | ((i & 0xCCCCCCCCu) >> 2u);
    i = ((i & 0x0F0F0F0Fu) << 4u) | ((i & 0xF0F0F0F0u) >> 4u);
    i = ((i & 0x00FF00FFu) << 8u) | ((i & 0xFF00FF00u) >> 8u);
    return double(i) * 2.3283064365386963e-10;
}

// L3 error between the LTC and the normalised BRDF lobe (MIS of both distributions)
double fitError(const LTC& ltc, V3 V, double a, double normF) {
    const int S = 1024;
    double err = 0.0;
    for (int i = 0; i < S; i++) {
        double u1 = (i + 0.5) / S, u2 = radicalInverse(i);
        {  // from the LTC
            V3 L = ltc.sample(u1, u2);
            double pl = ltc.eval(L), f = brdfCos(V, L, a) / normF, pb;
            sampleGGX(V, a, 0.0, 0.0, pb);
            V3 H = norm(V + L);
            pb = L.z > 0.0 ? D_GGX(std::max(H.z, 0.0), a) * std::max(H.z, 0.0) / (4.0 * std::max(dot(V, H), 1e-9)) : 0.0;
            double d = std::fabs(pl - f);
            err += d * d * d / std::max(0.5 * pl + 0.5 * pb, 1e-12);
        }
        {  // from the BRDF
            double pb;
            V3 L = sampleGGX(V, a, u1, u2, pb);
            double pl = ltc.eval(L), f = brdfCos(V, L, a) / normF;
            double d = std::fabs(pl - f);
            err += d * d * d / std::max(0.5 * pl + 0.5 * pb, 1e-12);
        }
    }
    return err / (2.0 * S);
}

// Nelder-Mead on 3 parameters
std::array<double, 3> nelderMead(std::function<double(const std::array<double, 3>&)> f, std::array<double, 3> x0, double step,
                                 int iters) {
    std::array<std::array<double, 3>, 4> p;
    std::array<double, 4> v;
    for (int i = 0; i < 4; i++) {
        p[i] = x0;
        if (i > 0) p[i][i - 1] += step;
        v[i] = f(p[i]);
    }
    for (int it = 0; it < iters; it++) {
        std::array<int, 4> idx{0, 1, 2, 3};
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return v[a] < v[b]; });
        auto pp = p;
        auto vv = v;
        for (int i = 0; i < 4; i++) { p[i] = pp[idx[i]]; v[i] = vv[idx[i]]; }
        std::array<double, 3> c{0, 0, 0};
        for (int i = 0; i < 3; i++)
            for (int k = 0; k < 3; k++) c[k] += p[i][k] / 3.0;
        auto lerp = [&](double t) {
            std::array<double, 3> r;
            for (int k = 0; k < 3; k++) r[k] = c[k] + t * (p[3][k] - c[k]);
            return r;
        };
        auto xr = lerp(-1.0);
        double fr = f(xr);
        if (fr < v[0]) {
            auto xe = lerp(-2.0);
            double fe = f(xe);
            if (fe < fr) { p[3] = xe; v[3] = fe; } else { p[3] = xr; v[3] = fr; }
        } else if (fr < v[2]) {
            p[3] = xr;
            v[3] = fr;
        } else {
            auto xc = lerp(fr < v[3] ? -0.5 : 0.5);
            double fc = f(xc);
            if (fc < std::min(fr, v[3])) {
                p[3] = xc;
                v[3] = fc;
            } else {
                for (int i = 1; i < 4; i++) {
                    for (int k = 0; k < 3; k++) p[i][k] = p[0][k] + 0.5 * (p[i][k] - p[0][k]);
                    v[i] = f(p[i]);
                }
            }
        }
    }
    int best = int(std::min_element(v.begin(), v.end()) - v.begin());
    return p[best];
}

// ---- polygon integration of the clamped cosine (for validation): exact edge formula with horizon clipping
double integrateEdge(V3 a, V3 b) {
    a = norm(a);
    b = norm(b);
    double c = std::clamp(dot(a, b), -1.0, 1.0), th = std::acos(c), s = std::sin(th);
    return cross(a, b).z * (th > 1e-6 ? th / s : 1.0);
}
double polygonCosine(std::vector<V3> poly) {  // integral of max(cos,0)/pi over the polygon (form factor)
    std::vector<V3> clipped;
    for (size_t i = 0; i < poly.size(); i++) {
        V3 a = poly[i], b = poly[(i + 1) % poly.size()];
        if (a.z >= 0.0) clipped.push_back(a);
        if ((a.z >= 0.0) != (b.z >= 0.0)) clipped.push_back(a + (b - a) * (a.z / (a.z - b.z)));
    }
    if (clipped.size() < 3) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < clipped.size(); i++) sum += integrateEdge(clipped[i], clipped[(i + 1) % clipped.size()]);
    return std::fabs(sum) / (2.0 * PI);  // winding-independent (facing is decided separately)
}

int main(int argc, char** argv) {
    const char* out = argc > 1 ? argv[1] : "ltc_table.inc";
    std::vector<std::array<double, 4>> table(N * N);
    std::vector<double> normTab(N * N);
    std::vector<LTC> ltcs(N * N);
    // Rough to smooth, grazing to normal: each fit starts from its neighbour (the lobe changes smoothly).
    std::array<double, 3> prevRow{1, 1, 0};
    for (int ri = N - 1; ri >= 0; ri--) {
        double rough = std::max(double(ri) / (N - 1), 0.02);
        double a = rough * rough;
        std::array<double, 3> prev = prevRow;
        for (int ti = 0; ti < N; ti++) {
            double x = double(ti) / (N - 1);
            double cosT = std::max(1.0 - x * x, 1e-4);
            V3 V{std::sqrt(1.0 - cosT * cosT), 0.0, cosT};
            // Normalisation and average direction of the lobe.
            double normF = 0.0;
            V3 avg{0, 0, 0};
            const int S = 4096;
            for (int i = 0; i < S; i++) {
                double pdf;
                V3 L = sampleGGX(V, a, (i + 0.5) / S, radicalInverse(i), pdf);
                if (pdf <= 0.0) continue;
                double w = brdfCos(V, L, a) / pdf;
                normF += w;
                avg = avg + L * w;
            }
            normF /= S;
            avg.y = 0.0;
            avg = len(avg) > 0.0 ? norm(avg) : V3{0, 0, 1};
            if (normF <= 1e-8) normF = 1e-8;
            auto err = [&](const std::array<double, 3>& p) {
                if (p[0] <= 1e-5 || p[1] <= 1e-5) return 1e30;
                return fitError(makeLTC(avg, p[0], p[1], p[2]), V, a, normF);
            };
            std::array<double, 3> start = prev;
            if (ri == N - 1 && ti == 0) start = {1.0, 1.0, 0.0};  // roughness 1, normal view: almost a cosine
            auto best = nelderMead(err, start, 0.05 * std::max(a, 0.05), 120);
            LTC l = makeLTC(avg, best[0], best[1], best[2]);
            ltcs[ti * N + ri] = l;
            // normalised inverse (m11 = 1)
            M3 Mi = l.Minv;
            double s = Mi.m[1][1];
            table[ti * N + ri] = {Mi.m[0][0] / s, Mi.m[2][0] / s, Mi.m[0][2] / s, Mi.m[2][2] / s};
            normTab[ti * N + ri] = normF;
            prev = best;
            if (ti == 0) prevRow = best;
        }
        fprintf(stderr, "roughness %.3f done\n", rough);
    }

    // ---- validation: LTC polygon integral vs brute-force integration of the BRDF over random rectangles
    double sumAbs = 0.0, sumRef = 0.0;
    int count = 0;
    unsigned seed = 1234;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return (seed >> 8) / 16777216.0; };
    for (int test = 0; test < 200; test++) {
        int ri = 4 + int(rnd() * (N - 5)), ti = int(rnd() * (N - 1));
        double rough = std::max(double(ri) / (N - 1), 0.02), a = rough * rough;
        double x = double(ti) / (N - 1), cosT = std::max(1.0 - x * x, 1e-4);
        V3 V{std::sqrt(1.0 - cosT * cosT), 0.0, cosT};
        // random rectangle in the upper hemisphere
        V3 c{rnd() * 4 - 2, rnd() * 4 - 2, 0.5 + rnd() * 2};
        V3 u = norm(V3{rnd() - 0.5, rnd() - 0.5, rnd() - 0.5}), w = norm(cross(u, V3{0.3, 0.7, 0.2}));
        double su = 0.2 + rnd(), sw = 0.2 + rnd();
        std::vector<V3> quad{c - u * su - w * sw, c + u * su - w * sw, c + u * su + w * sw, c - u * su + w * sw};
        if (dot(cross(quad[1] - quad[0], quad[2] - quad[0]), c) > 0) std::reverse(quad.begin(), quad.end());  // face the origin
        // reference: integrate brdfCos over the rectangle's solid angle by sampling the BRDF
        double ref = 0.0;
        const int S = 20000;
        for (int i = 0; i < S; i++) {
            double pdf;
            V3 L = sampleGGX(V, a, (i + 0.5) / S, radicalInverse(i), pdf);
            if (pdf <= 0.0 || L.z <= 0.0) continue;
            // ray-rectangle test
            V3 n = cross(quad[1] - quad[0], quad[3] - quad[0]);
            double t = dot(quad[0], n) / dot(L, n);
            if (t <= 0.0) continue;
            V3 Pp = L * t - quad[0];
            double s1 = dot(Pp, quad[1] - quad[0]) / dot(quad[1] - quad[0], quad[1] - quad[0]);
            double s2 = dot(Pp, quad[3] - quad[0]) / dot(quad[3] - quad[0], quad[3] - quad[0]);
            if (s1 < 0 || s1 > 1 || s2 < 0 || s2 > 1) continue;
            ref += brdfCos(V, L, a) / pdf;
        }
        ref /= S;
        const LTC& l = ltcs[ti * N + ri];
        std::vector<V3> tq;
        for (auto& q : quad) tq.push_back(mul(l.Minv, q));
        double ltcVal = polygonCosine(tq) * normTab[ti * N + ri];
        if (test < 6) fprintf(stderr, "  rough %.2f cos %.2f: reference %.5f  ltc %.5f\n", rough, cosT, ref, ltcVal);
        sumAbs += std::fabs(ltcVal - ref);
        sumRef += ref;
        count++;
    }
    fprintf(stderr, "validation: mean |LTC - reference| / mean reference = %.3f over %d rectangles\n", sumAbs / std::max(sumRef, 1e-12), count);

    FILE* f = fopen(out, "w");
    fprintf(f, "// Generated by tools/ltc_fit.cpp: inverse LTC matrices for GGX + height-correlated Smith.\n");
    fprintf(f, "// %d x %d entries, x = roughness, y = sqrt(1 - cos(theta)); (a, b, c, d): Minv = mat3(a,0,b, 0,1,0, c,0,d).\n", N, N);
    fprintf(f, "static const float kLtcTable[%d * %d * 4] = {\n", N, N);
    for (int i = 0; i < N * N; i++)
        fprintf(f, "%.6g,%.6g,%.6g,%.6g,%s", table[i][0], table[i][1], table[i][2], table[i][3], (i % 4 == 3) ? "\n" : "");
    fprintf(f, "};\n");
    fclose(f);
    return 0;
}
