// MuJoCo 3.16's convex collision of a mesh geom with a 2D flex element (engine_collision_flex.c mjc_GeomElem ->
// engine_collision_convex.c mjc_ConvexElem -> mjc_penetration -> engine_collision_gjk.c mjc_ccd: native GJK, gjkIntersect, EPA),
// ported function by function for the one pair type the cloth scene needs: obj1 = a mesh geom (MuJoCo collides every mesh by its
// convex hull: the support point is the hull vertex of largest projection), obj2 = a flex triangle inflated by the flex radius
// (support: the triangle vertex of largest projection plus radius times the direction, mjc_flexSupport). One contact per pair
// (mjc_ConvexElem asks for one: no multi-contact), at the midpoint of the two witness points, normal from the geom to the element,
// distance = margin + signed witness distance; MuJoCo's mjc_fixNormal does nothing for a mesh and a flex element.
//
// The functions below keep MuJoCo's names, branches, constants (ccd_iterations 35, ccd_tolerance 1e-6, mjMINVAL 1e-15) and the
// order of the floating-point operations (plain double[3] arithmetic, compiled with -ffp-contract=off), so that a pair gives
// MuJoCo's contact to round-off (tests/test_cloth_mj_vs_mujoco.py). Differences, each without effect on the result:
//   * the mesh support searches the hull vertices exhaustively (MuJoCo's mjc_meshSupport, used by MuJoCo for meshes of fewer than
//     10 vertices; larger meshes use mjc_hillclimbSupport on the hull graph, which reaches the same vertex: on a convex hull a
//     local maximum of the projection is the global one; only exact ties between two hull vertices may be broken differently);
//   * the hull vertices are given in double in the geom frame (MuJoCo stores float32 vertices in the mesh's inertial frame);
//   * the code paths for spheres, capsules, boxes, height fields, distance queries (dist_cutoff > 0) and multiple contacts are
//     not ported (not reachable for this pair).
// MuJoCo is Copyright 2021-2026 DeepMind Technologies Limited, Apache License 2.0 (third_party/README.md); this file is a
// derivative of its engine_collision_gjk.c / engine_collision_convex.c and keeps that notice.
#pragma once

#include <cfloat>
#include <cmath>
#include <vector>

namespace mjc {
namespace ccd {

constexpr double mjMINVAL = 1e-15;
constexpr double mjMAXVAL = 1e10;
constexpr double mjMINVAL2 = mjMINVAL * mjMINVAL;
constexpr double mjMAXVAL2 = mjMAXVAL * mjMAXVAL;
constexpr double mjMINDIST2 = mjMINVAL2;
constexpr double mjMINDIST3 = mjMINVAL2;
constexpr double mjMINDIST4 = mjMINVAL2;
constexpr double mjMINEPATOL = mjMINVAL;
constexpr double mjMAX_LIMIT = DBL_MAX;

enum { mjEPA_NOCONTACT = -1, mjEPA_SUCCESS = 0, mjEPA_P2_INVALID_FACES, mjEPA_P2_NONCONVEX, mjEPA_P2_ORIGIN_ON_FACE,
       mjEPA_P3_BAD_NORMAL, mjEPA_P3_INVALID_V4, mjEPA_P3_INVALID_V5, mjEPA_P3_MISSING_ORIGIN, mjEPA_P3_ORIGIN_ON_FACE,
       mjEPA_P4_MISSING_ORIGIN };

// ---------------------------------------------------------------------------------------------- vector utils (MuJoCo's order)
inline void add3(double r[3], const double a[3], const double b[3]) { r[0] = a[0] + b[0]; r[1] = a[1] + b[1]; r[2] = a[2] + b[2]; }
inline void sub3(double r[3], const double a[3], const double b[3]) { r[0] = a[0] - b[0]; r[1] = a[1] - b[1]; r[2] = a[2] - b[2]; }
inline double dot3(const double a[3], const double b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double norm3(const double v[3]) { return std::sqrt(dot3(v, v)); }
inline void copy3(double r[3], const double v[3]) { r[0] = v[0]; r[1] = v[1]; r[2] = v[2]; }
inline void scl3(double r[3], const double v[3], double s) { r[0] = v[0] * s; r[1] = v[1] * s; r[2] = v[2] * s; }
inline void cross3(double r[3], const double a[3], const double b[3]) {
    r[0] = a[1] * b[2] - a[2] * b[1];
    r[1] = a[2] * b[0] - a[0] * b[2];
    r[2] = a[0] * b[1] - a[1] * b[0];
}
inline double det3(const double v1[3], const double v2[3], const double v3[3]) {
    // v1 * (v2 x v3)
    return v1[0] * (v2[1] * v3[2] - v2[2] * v3[1]) + v1[1] * (v2[2] * v3[0] - v2[0] * v3[2]) + v1[2] * (v2[0] * v3[1] - v2[1] * v3[0]);
}
inline void mulMatVec3(double r[3], const double m[9], const double v[3]) {      // mju_mulMatVec3
    double t0 = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
    double t1 = m[3] * v[0] + m[4] * v[1] + m[5] * v[2];
    double t2 = m[6] * v[0] + m[7] * v[1] + m[8] * v[2];
    r[0] = t0; r[1] = t1; r[2] = t2;
}
inline double mabs(double x) { return x < 0 ? -x : x; }

// ---------------------------------------------------------------------------------------------- objects
struct Obj {
    // mesh geom (obj1): hull vertices in the geom frame, geom pose (mat row-major as MuJoCo's geom_xmat), margin
    const double* mverts = nullptr;
    int nvert = 0;
    double pos[3] = {0, 0, 0};
    double mat[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double margin = 0;
    int vertindex = -1;
    bool is_mesh = true;
    // flex triangle (obj2): vertex positions, radius, element AABB centre
    const double* tv[3] = {nullptr, nullptr, nullptr};
    double radius = 0;
    double center[3] = {0, 0, 0};
};

struct Vertex {
    double vert[3];
    double vert1[3];
    double vert2[3];
    int index1, index2;
};

struct Status {
    int separated = 0;
    double dist[1] = {0};
    double x1[3] = {0, 0, 0}, x2[3] = {0, 0, 0};
    int nx = 0;
    int max_iterations = 35;
    double tolerance = 1e-6;
    int max_contacts = 1;
    double dist_cutoff = 0;
    int gjk_iterations = 0, epa_iterations = 0, epa_status = mjEPA_NOCONTACT;
    Vertex simplex[4];
    int nsimplex = 0;
};

// mjc_meshSupport (exhaustive search, with the cached vertex of the previous call)
inline void meshSupport(double res[3], Obj* obj, const double dir[3]) {
    const double* mat = obj->mat;
    double local_dir[3];
    local_dir[0] = mat[0] * dir[0] + mat[3] * dir[1] + mat[6] * dir[2];      // mulMatTVec3
    local_dir[1] = mat[1] * dir[0] + mat[4] * dir[1] + mat[7] * dir[2];
    local_dir[2] = mat[2] * dir[0] + mat[5] * dir[1] + mat[8] * dir[2];
    double mx = -FLT_MAX;
    int imax = 0;
    const double* v = obj->mverts;
    if (obj->vertindex >= 0) {
        imax = obj->vertindex;
        mx = local_dir[0] * v[3 * imax] + local_dir[1] * v[3 * imax + 1] + local_dir[2] * v[3 * imax + 2];
    }
    for (int i = 0; i < obj->nvert; i++) {
        double vdot = local_dir[0] * v[3 * i] + local_dir[1] * v[3 * i + 1] + local_dir[2] * v[3 * i + 2];
        if (vdot > mx) {
            mx = vdot;
            imax = i;
        }
    }
    obj->vertindex = imax;
    const double* p = v + 3 * imax;
    // localToGlobal
    res[0] = mat[0] * p[0] + mat[1] * p[1] + mat[2] * p[2];
    res[1] = mat[3] * p[0] + mat[4] * p[1] + mat[5] * p[2];
    res[2] = mat[6] * p[0] + mat[7] * p[1] + mat[8] * p[2];
    res[0] += obj->pos[0];
    res[1] += obj->pos[1];
    res[2] += obj->pos[2];
}

// mjc_flexSupport for an element of a 2D flex
inline void flexSupport(double res[3], Obj* obj, const double dir[3]) {
    copy3(res, obj->tv[0]);
    double best = dot3(res, dir);
    for (int i = 1; i <= 2; i++) {
        double dot = dot3(obj->tv[i], dir);
        if (dot > best) {
            best = dot;
            copy3(res, obj->tv[i]);
        }
    }
    // add radius and margin/2 (mji_addToScl3)
    double s = obj->radius + 0.5 * obj->margin;
    res[0] += dir[0] * s;
    res[1] += dir[1] * s;
    res[2] += dir[2] * s;
}

inline void objSupport(double res[3], Obj* obj, const double dir[3]) {
    if (obj->is_mesh) meshSupport(res, obj, dir);
    else flexSupport(res, obj, dir);
}

// support (engine_collision_gjk.c): S_{A-B}(dir) = S_A(dir) - S_B(-dir); a geom's margin adds margin/2 along dir
inline void support(Vertex* v, Obj* obj1, Obj* obj2, const double dir[3], const double dir_neg[3]) {
    objSupport(v->vert1, obj1, dir);
    if (obj1->margin > 0 && obj1->is_mesh) {
        double margin = 0.5 * obj1->margin;
        v->vert1[0] += dir[0] * margin;
        v->vert1[1] += dir[1] * margin;
        v->vert1[2] += dir[2] * margin;
    }
    objSupport(v->vert2, obj2, dir_neg);
    if (obj2->margin > 0 && obj2->is_mesh) {
        double margin = 0.5 * obj2->margin;
        v->vert2[0] += dir_neg[0] * margin;
        v->vert2[1] += dir_neg[1] * margin;
        v->vert2[2] += dir_neg[2] * margin;
    }
    sub3(v->vert, v->vert1, v->vert2);
    v->index1 = obj1->is_mesh ? obj1->vertindex : -1;
    v->index2 = obj2->is_mesh ? obj2->vertindex : -1;
}

inline void gjkSupport(Vertex* v, Obj* obj1, Obj* obj2, const double x_k[3], double x_norm) {
    double dir[3], dir_neg[3];
    scl3(dir_neg, x_k, 1 / x_norm);
    scl3(dir, dir_neg, -1);
    support(v, obj1, obj2, dir, dir_neg);
}

inline void gjkIntersectSupport(Vertex* v, Obj* obj1, Obj* obj2, const double dir[3]) {
    double dir_neg[3] = {-dir[0], -dir[1], -dir[2]};
    support(v, obj1, obj2, dir, dir_neg);
}

inline double signedDistance(double normal[3], const Vertex* v1, const Vertex* v2, const Vertex* v3) {
    double diff1[3], diff2[3];
    sub3(diff1, v3->vert, v1->vert);
    sub3(diff2, v2->vert, v1->vert);
    cross3(normal, diff1, diff2);
    double norm2 = dot3(normal, normal);
    if (norm2 > mjMINVAL2 && norm2 < mjMAXVAL2) {
        scl3(normal, normal, 1 / std::sqrt(norm2));
        return dot3(normal, v1->vert);
    }
    return mjMAX_LIMIT;
}

inline int gjkIntersect(Status* status, Obj* obj1, Obj* obj2) {
    Vertex simplex[4] = {status->simplex[0], status->simplex[1], status->simplex[2], status->simplex[3]};
    int s[4] = {0, 1, 2, 3};
    int k = status->gjk_iterations, kmax = status->max_iterations;
    for (; k < kmax; k++) {
        double dist[4], normals[12];
        dist[0] = signedDistance(&normals[0], simplex + s[2], simplex + s[1], simplex + s[3]);
        dist[1] = signedDistance(&normals[3], simplex + s[0], simplex + s[2], simplex + s[3]);
        dist[2] = signedDistance(&normals[6], simplex + s[1], simplex + s[0], simplex + s[3]);
        dist[3] = signedDistance(&normals[9], simplex + s[0], simplex + s[1], simplex + s[2]);
        if (!dist[3] || !dist[2] || !dist[1] || !dist[0]) {
            status->gjk_iterations = k;
            return -1;
        }
        int i = (dist[0] < dist[1]) ? 0 : 1;
        int j = (dist[2] < dist[3]) ? 2 : 3;
        int index = (dist[i] < dist[j]) ? i : j;
        if (dist[index] > 0) {
            status->nsimplex = 4;
            status->simplex[0] = simplex[s[0]];
            status->simplex[1] = simplex[s[1]];
            status->simplex[2] = simplex[s[2]];
            status->simplex[3] = simplex[s[3]];
            status->gjk_iterations = k;
            return 1;
        }
        gjkIntersectSupport(simplex + s[index], obj1, obj2, normals + 3 * index);
        if (dot3(&normals[3 * index], simplex[s[index]].vert) < 0) {
            status->nsimplex = 0;
            status->gjk_iterations = k;
            return 0;
        }
        i = (index + 1) & 3;
        j = (index + 2) & 3;
        int swap = s[i];
        s[i] = s[j];
        s[j] = swap;
    }
    status->gjk_iterations = k;
    return -1;
}

inline void lincomb(double res[3], const double* coef, int n, const double* v1, const double* v2, const double* v3,
                    const double* v4) {
    switch (n) {
        case 0: res[0] = res[1] = res[2] = 0; break;
        case 1:
            res[0] = coef[0] * v1[0];
            res[1] = coef[0] * v1[1];
            res[2] = coef[0] * v1[2];
            break;
        case 2:
            res[0] = coef[0] * v1[0] + coef[1] * v2[0];
            res[1] = coef[0] * v1[1] + coef[1] * v2[1];
            res[2] = coef[0] * v1[2] + coef[1] * v2[2];
            break;
        case 3:
            res[0] = coef[0] * v1[0] + coef[1] * v2[0] + coef[2] * v3[0];
            res[1] = coef[0] * v1[1] + coef[1] * v2[1] + coef[2] * v3[1];
            res[2] = coef[0] * v1[2] + coef[1] * v2[2] + coef[2] * v3[2];
            break;
        case 4:
            res[0] = coef[0] * v1[0] + coef[1] * v2[0] + coef[2] * v3[0] + coef[3] * v4[0];
            res[1] = coef[0] * v1[1] + coef[1] * v2[1] + coef[2] * v3[1] + coef[3] * v4[1];
            res[2] = coef[0] * v1[2] + coef[1] * v2[2] + coef[2] * v3[2] + coef[3] * v4[2];
            break;
    }
}

inline int projectOriginPlane(double res[3], const double v1[3], const double v2[3], const double v3[3]) {
    double diff21[3], diff31[3], diff32[3], n[3], nv, nn;
    sub3(diff21, v2, v1);
    sub3(diff31, v3, v1);
    sub3(diff32, v3, v2);
    cross3(n, diff32, diff21);
    nv = dot3(n, v2);
    nn = dot3(n, n);
    if (nn == 0) return 1;
    if (nv != 0 && nn > mjMINVAL) {
        scl3(res, n, nv / nn);
        return 0;
    }
    cross3(n, diff21, diff31);
    nv = dot3(n, v1);
    nn = dot3(n, n);
    if (nn == 0) return 1;
    if (nv != 0 && nn > mjMINVAL) {
        scl3(res, n, nv / nn);
        return 0;
    }
    cross3(n, diff31, diff32);
    nv = dot3(n, v3);
    nn = dot3(n, n);
    scl3(res, n, nv / nn);
    return 0;
}

inline void projectOriginLine(double res[3], const double v1[3], const double v2[3]) {
    double diff[3];
    sub3(diff, v2, v1);
    double scl = -(dot3(v2, diff) / dot3(diff, diff));
    res[0] = v2[0] + scl * diff[0];
    res[1] = v2[1] + scl * diff[1];
    res[2] = v2[2] + scl * diff[2];
}

inline int sameSign2(double a, double b) {
    if (a > 0 && b > 0) return 1;
    if (a < 0 && b < 0) return -1;
    return 0;
}

inline void S1D(double lambda[2], const double s1[3], const double s2[3]) {
    double p_o[3];
    projectOriginLine(p_o, s1, s2);
    double mu = s1[0] - s2[0];
    double mu_max = mu;
    int index = 0;
    mu = s1[1] - s2[1];
    if (mabs(mu) >= mabs(mu_max)) {
        mu_max = mu;
        index = 1;
    }
    mu = s1[2] - s2[2];
    if (mabs(mu) >= mabs(mu_max)) {
        mu_max = mu;
        index = 2;
    }
    double C1 = p_o[index] - s2[index];
    double C2 = s1[index] - p_o[index];
    int same = sameSign2(mu_max, C1) && sameSign2(mu_max, C2);
    lambda[0] = same ? C1 / mu_max : 0;
    lambda[1] = same ? C2 / mu_max : 1;
}

inline void S2D(double lambda[3], const double s1[3], const double s2[3], const double s3[3]) {
    double p_o[3];
    if (projectOriginPlane(p_o, s1, s2, s3)) {
        S1D(lambda, s1, s2);
        lambda[2] = 0;
        return;
    }
    double M_14 = s2[1] * s3[2] - s2[2] * s3[1] - s1[1] * s3[2] + s1[2] * s3[1] + s1[1] * s2[2] - s1[2] * s2[1];
    double M_24 = s2[0] * s3[2] - s2[2] * s3[0] - s1[0] * s3[2] + s1[2] * s3[0] + s1[0] * s2[2] - s1[2] * s2[0];
    double M_34 = s2[0] * s3[1] - s2[1] * s3[0] - s1[0] * s3[1] + s1[1] * s3[0] + s1[0] * s2[1] - s1[1] * s2[0];
    double M_max = 0;
    double s1_2D[2], s2_2D[2], s3_2D[2], p_o_2D[2];
    double mu1 = mabs(M_14), mu2 = mabs(M_24), mu3 = mabs(M_34);
    int a, b;
    if (mu1 >= mu2 && mu1 >= mu3) {
        M_max = M_14; a = 1; b = 2;
    } else if (mu2 >= mu3) {
        M_max = M_24; a = 0; b = 2;
    } else {
        M_max = M_34; a = 0; b = 1;
    }
    s1_2D[0] = s1[a]; s1_2D[1] = s1[b];
    s2_2D[0] = s2[a]; s2_2D[1] = s2[b];
    s3_2D[0] = s3[a]; s3_2D[1] = s3[b];
    p_o_2D[0] = p_o[a]; p_o_2D[1] = p_o[b];
    double C31 = p_o_2D[0] * s2_2D[1] + p_o_2D[1] * s3_2D[0] + s2_2D[0] * s3_2D[1] - p_o_2D[0] * s3_2D[1] - p_o_2D[1] * s2_2D[0] -
                 s3_2D[0] * s2_2D[1];
    double C32 = p_o_2D[0] * s3_2D[1] + p_o_2D[1] * s1_2D[0] + s3_2D[0] * s1_2D[1] - p_o_2D[0] * s1_2D[1] - p_o_2D[1] * s3_2D[0] -
                 s1_2D[0] * s3_2D[1];
    double C33 = p_o_2D[0] * s1_2D[1] + p_o_2D[1] * s2_2D[0] + s1_2D[0] * s2_2D[1] - p_o_2D[0] * s2_2D[1] - p_o_2D[1] * s1_2D[0] -
                 s2_2D[0] * s1_2D[1];
    int comp1 = sameSign2(M_max, C31), comp2 = sameSign2(M_max, C32), comp3 = sameSign2(M_max, C33);
    if (comp1 && comp2 && comp3) {
        lambda[0] = C31 / M_max;
        lambda[1] = C32 / M_max;
        lambda[2] = C33 / M_max;
        return;
    }
    double dmin = mjMAX_LIMIT;
    if (!comp1) {
        double l1[2], x[3];
        S1D(l1, s2, s3);
        lincomb(x, l1, 2, s2, s3, nullptr, nullptr);
        double d = dot3(x, x);
        lambda[0] = 0;
        lambda[1] = l1[0];
        lambda[2] = l1[1];
        dmin = d;
    }
    if (!comp2) {
        double l1[2], x[3];
        S1D(l1, s1, s3);
        lincomb(x, l1, 2, s1, s3, nullptr, nullptr);
        double d = dot3(x, x);
        if (d < dmin) {
            lambda[0] = l1[0];
            lambda[1] = 0;
            lambda[2] = l1[1];
            dmin = d;
        }
    }
    if (!comp3) {
        double l1[2], x[3];
        S1D(l1, s1, s2);
        lincomb(x, l1, 2, s1, s2, nullptr, nullptr);
        double d = dot3(x, x);
        if (d < dmin) {
            lambda[0] = l1[0];
            lambda[1] = l1[1];
            lambda[2] = 0;
        }
    }
}

inline void S3D(double lambda[4], const double s1[3], const double s2[3], const double s3[3], const double s4[3]) {
    double C41 = -det3(s2, s3, s4);
    double C42 = det3(s1, s3, s4);
    double C43 = -det3(s1, s2, s4);
    double C44 = det3(s1, s2, s3);
    double m_det = C41 + C42 + C43 + C44;
    int comp1 = sameSign2(m_det, C41), comp2 = sameSign2(m_det, C42), comp3 = sameSign2(m_det, C43), comp4 = sameSign2(m_det, C44);
    if (comp1 && comp2 && comp3 && comp4) {
        lambda[0] = C41 / m_det;
        lambda[1] = C42 / m_det;
        lambda[2] = C43 / m_det;
        lambda[3] = C44 / m_det;
        return;
    }
    double dmin = mjMAX_LIMIT;
    if (!comp1) {
        double l2[3], x[3];
        S2D(l2, s2, s3, s4);
        lincomb(x, l2, 3, s2, s3, s4, nullptr);
        double d = dot3(x, x);
        lambda[0] = 0;
        lambda[1] = l2[0];
        lambda[2] = l2[1];
        lambda[3] = l2[2];
        dmin = d;
    }
    if (!comp2) {
        double l2[3], x[3];
        S2D(l2, s1, s3, s4);
        lincomb(x, l2, 3, s1, s3, s4, nullptr);
        double d = dot3(x, x);
        if (d < dmin) {
            lambda[0] = l2[0];
            lambda[1] = 0;
            lambda[2] = l2[1];
            lambda[3] = l2[2];
            dmin = d;
        }
    }
    if (!comp3) {
        double l2[3], x[3];
        S2D(l2, s1, s2, s4);
        lincomb(x, l2, 3, s1, s2, s4, nullptr);
        double d = dot3(x, x);
        if (d < dmin) {
            lambda[0] = l2[0];
            lambda[1] = l2[1];
            lambda[2] = 0;
            lambda[3] = l2[2];
            dmin = d;
        }
    }
    if (!comp4) {
        double l2[3], x[3];
        S2D(l2, s1, s2, s3);
        lincomb(x, l2, 3, s1, s2, s3, nullptr);
        double d = dot3(x, x);
        if (d < dmin) {
            lambda[0] = l2[0];
            lambda[1] = l2[1];
            lambda[2] = l2[2];
            lambda[3] = 0;
        }
    }
}

inline void subdistance(double lambda[4], int n, const Vertex simplex[4]) {
    lambda[0] = lambda[1] = lambda[2] = lambda[3] = 0;
    switch (n) {
        case 4: S3D(lambda, simplex[0].vert, simplex[1].vert, simplex[2].vert, simplex[3].vert); break;
        case 3: S2D(lambda, simplex[0].vert, simplex[1].vert, simplex[2].vert); break;
        case 2: S1D(lambda, simplex[0].vert, simplex[1].vert); break;
        default: lambda[0] = 1; break;
    }
}

// GJK (the mesh is discrete only without margin; the flex element is never discrete)
inline void gjk(Status* status, Obj* obj1, Obj* obj2) {
    int get_dist = status->dist_cutoff > 0;
    int backup_gjk = !get_dist;
    Vertex* simplex = status->simplex;
    int n = 0;
    int k = 0;
    int kmax = status->max_iterations;
    double* x1_k = status->x1;
    double* x2_k = status->x2;
    double x_k[3];
    double lambda[4];
    double tol2 = status->tolerance * status->tolerance;
    status->separated = 0;
    int discrete = 0;                           // discreteGeom(flex element) is 0
    double epsilon = discrete ? 0 : 0.5 * tol2;
    double min_norm = (discrete || get_dist) ? mjMINVAL : status->tolerance;
    sub3(x_k, x1_k, x2_k);
    double x_norm = norm3(x_k), x_norm_prev = 0;

    for (; k < kmax; k++) {
        if (x_norm < min_norm || mabs(x_norm_prev - x_norm) < mjMINVAL) break;
        gjkSupport(simplex + n, obj1, obj2, x_k, x_norm);
        double* s_k = simplex[n].vert;
        double diff[3] = {x_k[0] - s_k[0], x_k[1] - s_k[1], x_k[2] - s_k[2]};
        if (dot3(x_k, diff) < epsilon) break;
        double lower = dot3(x_k, s_k);
        if (!get_dist) {
            if (lower > 0) {
                status->separated = 1;
                status->gjk_iterations = k;
                status->nsimplex = 0;
                status->nx = 0;
                status->dist[0] = mjMAX_LIMIT;
                return;
            }
        } else if (status->dist_cutoff < mjMAX_LIMIT) {
            if (lower > 0 && lower >= status->dist_cutoff * x_norm) {
                status->separated = 1;
                status->gjk_iterations = k;
                status->nsimplex = 0;
                status->nx = 0;
                status->dist[0] = mjMAX_LIMIT;
                return;
            }
        }
        if (n == 3 && backup_gjk) {
            status->gjk_iterations = k;
            int ret = gjkIntersect(status, obj1, obj2);
            if (ret != -1) {
                status->nx = 0;
                status->separated = ret == 0;
                status->dist[0] = ret > 0 ? 0 : mjMAX_LIMIT;
                return;
            }
            k = status->gjk_iterations;
            backup_gjk = 0;
        }
        subdistance(lambda, n + 1, simplex);
        n = 0;
        for (int i = 0; i < 4; i++) {
            if (!lambda[i]) continue;
            simplex[n] = simplex[i];
            lambda[n++] = lambda[i];
        }
        if (n < 1) {
            status->gjk_iterations = k;
            status->nsimplex = 0;
            status->nx = 0;
            status->dist[0] = mjMAX_LIMIT;
            status->separated = 1;
            return;
        }
        lincomb(x_k, lambda, n, simplex[0].vert, simplex[1].vert, simplex[2].vert, simplex[3].vert);
        x_norm_prev = x_norm;
        x_norm = norm3(x_k);
        if (n == 4) break;
    }
    if (n > 0) {
        lincomb(x1_k, lambda, n, simplex[0].vert1, simplex[1].vert1, simplex[2].vert1, simplex[3].vert1);
        lincomb(x2_k, lambda, n, simplex[0].vert2, simplex[1].vert2, simplex[2].vert2, simplex[3].vert2);
    }
    Vertex tmp;
    gjkSupport(&tmp, obj1, obj2, x_k, x_norm);
    if (dot3(x_k, tmp.vert) > 0) status->separated = 1;
    status->nx = 1;
    status->gjk_iterations = k;
    status->nsimplex = n;
    status->dist[0] = (n == 4 && !status->separated) ? 0 : x_norm;
}

// ---------------------------------------------------------------------------------------------- EPA
struct Face {
    int verts;
    int adj[3];
    double v[3];
    double dist2;
    int index;
};

struct Polytope {
    std::vector<Vertex> verts;
    int nverts = 0;
    std::vector<Face> faces;
    int nfaces = 0;
    int maxfaces = 0;
    double center[3] = {0, 0, 0};
    std::vector<Face*> map;
    int nmap = 0;
    std::vector<int> hindices, hedges;
    int nedges = 0, maxedges = 0;
    const double* w = nullptr;
};

inline void vexpand(int out[3], int n) {
    out[0] = n & 0x3FF;
    out[1] = n >> 10 & 0x3FF;
    out[2] = n >> 20 & 0x3FF;
}

inline int epaSupport(Polytope* pt, Obj* obj1, Obj* obj2, const double d[3], double dnorm) {
    double dir[3] = {1, 0, 0}, dir_neg[3] = {-1, 0, 0};
    if (dnorm > mjMINVAL) {
        dir[0] = d[0] / dnorm;
        dir[1] = d[1] / dnorm;
        dir[2] = d[2] / dnorm;
        scl3(dir_neg, dir, -1);
    }
    int n = pt->nverts++;
    Vertex* v = pt->verts.data() + n;
    support(v, obj1, obj2, dir, dir_neg);
    return n;
}

inline int insertVertex(Polytope* pt, const Vertex* v) {
    int n = pt->nverts++;
    pt->verts[n] = *v;
    return n;
}

inline void deleteFace(Polytope* pt, Face* face) {
    if (face->index >= 0) {
        pt->map[face->index] = pt->map[--pt->nmap];
        pt->map[face->index]->index = face->index;
    }
    face->index = -2;
}

inline int maxFaces(Polytope* pt) { return pt->maxfaces - pt->nfaces; }

inline double attachFace(Polytope* pt, int v1, int v2, int v3, int adj1, int adj2, int adj3) {
    Face* face = &pt->faces[pt->nfaces++];
    face->verts = v1 + (v2 << 10) + (v3 << 20);
    face->adj[0] = adj1;
    face->adj[1] = adj2;
    face->adj[2] = adj3;
    int ret = projectOriginPlane(face->v, pt->verts[v3].vert, pt->verts[v2].vert, pt->verts[v1].vert);
    if (ret) return 0;
    double outward[3];
    sub3(outward, pt->verts[v1].vert, pt->center);
    if (dot3(face->v, outward) < 0) scl3(face->v, face->v, -1);
    face->dist2 = dot3(face->v, face->v);
    face->index = -1;
    return face->dist2;
}

inline void replaceSimplex3(Polytope* pt, Status* status, int v1, int v2, int v3) {
    status->nsimplex = 3;
    status->simplex[0] = pt->verts[v1];
    status->simplex[1] = pt->verts[v2];
    status->simplex[2] = pt->verts[v3];
    pt->nfaces = 0;
    pt->nverts = 0;
    pt->nmap = 0;
}

inline int sameSide(const double p0[3], const double p1[3], const double p2[3], const double p3[3]) {
    double diff1[3], diff2[3], diff3[3], diff4[3], n[3];
    sub3(diff1, p1, p0);
    sub3(diff2, p2, p0);
    cross3(n, diff1, diff2);
    sub3(diff3, p3, p0);
    double dot1 = dot3(n, diff3);
    scl3(diff4, p0, -1);
    double dot2 = dot3(n, diff4);
    if (dot1 > 0 && dot2 > 0) return 1;
    if (dot1 < 0 && dot2 < 0) return 1;
    return 0;
}

inline int testTetra(const double p0[3], const double p1[3], const double p2[3], const double p3[3]) {
    return sameSide(p0, p1, p2, p3) && sameSide(p1, p2, p3, p0) && sameSide(p2, p3, p0, p1) && sameSide(p3, p0, p1, p2);
}

inline void rotmat(double R[9], const double axis[3]) {
    double n = norm3(axis);
    double u1 = axis[0] / n, u2 = axis[1] / n, u3 = axis[2] / n;
    const double sn = 0.86602540378;
    const double cs = -0.5;
    R[0] = cs + u1 * u1 * (1 - cs);
    R[1] = u1 * u2 * (1 - cs) - u3 * sn;
    R[2] = u1 * u3 * (1 - cs) + u2 * sn;
    R[3] = u2 * u1 * (1 - cs) + u3 * sn;
    R[4] = cs + u2 * u2 * (1 - cs);
    R[5] = u2 * u3 * (1 - cs) - u1 * sn;
    R[6] = u1 * u3 * (1 - cs) - u2 * sn;
    R[7] = u2 * u3 * (1 - cs) + u1 * sn;
    R[8] = cs + u3 * u3 * (1 - cs);
}

inline int rayTriangle(const double v1[3], const double v2[3], const double v3[3], const double v4[3], const double v5[3]) {
    double diff12[3], diff13[3], diff14[3], diff15[3];
    sub3(diff12, v2, v1);
    sub3(diff13, v3, v1);
    sub3(diff14, v4, v1);
    sub3(diff15, v5, v1);
    double vol1 = det3(diff13, diff14, diff12);
    double vol2 = det3(diff14, diff15, diff12);
    double vol3 = det3(diff15, diff13, diff12);
    if (vol1 >= 0 && vol2 >= 0 && vol3 >= 0) return 1;
    if (vol1 <= 0 && vol2 <= 0 && vol3 <= 0) return -1;
    return 0;
}

inline void triAffineCoord(double lambda[3], const double v1[3], const double v2[3], const double v3[3], const double p[3]) {
    double M_14 = v2[1] * v3[2] - v2[2] * v3[1] - v1[1] * v3[2] + v1[2] * v3[1] + v1[1] * v2[2] - v1[2] * v2[1];
    double M_24 = v2[0] * v3[2] - v2[2] * v3[0] - v1[0] * v3[2] + v1[2] * v3[0] + v1[0] * v2[2] - v1[2] * v2[0];
    double M_34 = v2[0] * v3[1] - v2[1] * v3[0] - v1[0] * v3[1] + v1[1] * v3[0] + v1[0] * v2[1] - v1[1] * v2[0];
    double M_max = 0;
    int x, y;
    double mu1 = mabs(M_14), mu2 = mabs(M_24), mu3 = mabs(M_34);
    if (mu1 >= mu2 && mu1 >= mu3) {
        M_max = M_14; x = 1; y = 2;
    } else if (mu2 >= mu3) {
        M_max = M_24; x = 0; y = 2;
    } else {
        M_max = M_34; x = 0; y = 1;
    }
    double C31 = p[x] * v2[y] + p[y] * v3[x] + v2[x] * v3[y] - p[x] * v3[y] - p[y] * v2[x] - v3[x] * v2[y];
    double C32 = p[x] * v3[y] + p[y] * v1[x] + v3[x] * v1[y] - p[x] * v1[y] - p[y] * v3[x] - v1[x] * v3[y];
    double C33 = p[x] * v1[y] + p[y] * v2[x] + v1[x] * v2[y] - p[x] * v2[y] - p[y] * v1[x] - v2[x] * v1[y];
    lambda[0] = C31 / M_max;
    lambda[1] = C32 / M_max;
    lambda[2] = C33 / M_max;
}

inline int triPointIntersect(const double v1[3], const double v2[3], const double v3[3], const double p[3]) {
    double lambda[3];
    triAffineCoord(lambda, v1, v2, v3, p);
    if (lambda[0] < 0 || lambda[1] < 0 || lambda[2] < 0) return 0;
    double pr[3], diff[3];
    pr[0] = v1[0] * lambda[0] + v2[0] * lambda[1] + v3[0] * lambda[2];
    pr[1] = v1[1] * lambda[0] + v2[1] * lambda[1] + v3[1] * lambda[2];
    pr[2] = v1[2] * lambda[0] + v2[2] * lambda[1] + v3[2] * lambda[2];
    sub3(diff, pr, p);
    return norm3(diff) < mjMINVAL;
}

inline int polytope3(Polytope* pt, Status* status, Obj* obj1, Obj* obj2) {
    const double *v1 = status->simplex[0].vert, *v2 = status->simplex[1].vert, *v3 = status->simplex[2].vert;
    add3(pt->center, v1, v2);
    add3(pt->center, pt->center, v3);
    scl3(pt->center, pt->center, 1.0 / 3.0);
    double diff1[3], diff2[3], n[3], n_neg[3];
    sub3(diff1, v2, v1);
    sub3(diff2, v3, v1);
    cross3(n, diff1, diff2);
    double n_norm = norm3(n);
    if (n_norm < mjMINVAL) return mjEPA_P3_BAD_NORMAL;
    scl3(n_neg, n, -1);
    int v1i = insertVertex(pt, status->simplex + 0);
    int v2i = insertVertex(pt, status->simplex + 1);
    int v3i = insertVertex(pt, status->simplex + 2);
    int v5i = epaSupport(pt, obj1, obj2, n_neg, n_norm);
    int v4i = epaSupport(pt, obj1, obj2, n, n_norm);
    // the simplex pointers v1..v3 point into status (not reallocated); the polytope copies are equal
    double* v4 = pt->verts[v4i].vert;
    double* v5 = pt->verts[v5i].vert;
    if (triPointIntersect(v1, v2, v3, v4)) return mjEPA_P3_INVALID_V4;
    if (triPointIntersect(v1, v2, v3, v5)) return mjEPA_P3_INVALID_V5;
    double d4[3], d5[3];
    sub3(d4, v4, v1);
    sub3(d5, v5, v1);
    if (dot3(n, d4) < mjMINEPATOL * n_norm || dot3(n_neg, d5) < mjMINEPATOL * n_norm) return mjEPA_P3_ORIGIN_ON_FACE;
    if (status->dist[0] > 10 * mjMINVAL && !testTetra(v1, v2, v3, v4) && !testTetra(v1, v2, v3, v5)) return mjEPA_P3_MISSING_ORIGIN;
    if (attachFace(pt, v4i, v1i, v2i, 1, 3, 2) < mjMINDIST3) return mjEPA_P3_ORIGIN_ON_FACE;
    if (attachFace(pt, v4i, v3i, v1i, 2, 4, 0) < mjMINDIST3) return mjEPA_P3_ORIGIN_ON_FACE;
    if (attachFace(pt, v4i, v2i, v3i, 0, 5, 1) < mjMINDIST3) return mjEPA_P3_ORIGIN_ON_FACE;
    if (attachFace(pt, v5i, v2i, v1i, 5, 0, 4) < mjMINDIST3) return mjEPA_P3_ORIGIN_ON_FACE;
    if (attachFace(pt, v5i, v1i, v3i, 3, 1, 5) < mjMINDIST3) return mjEPA_P3_ORIGIN_ON_FACE;
    if (attachFace(pt, v5i, v3i, v2i, 4, 2, 3) < mjMINDIST3) return mjEPA_P3_ORIGIN_ON_FACE;
    for (int i = 0; i < 6; i++) {
        pt->map[i] = pt->faces.data() + i;
        pt->faces[i].index = i;
    }
    pt->nmap = 6;
    return 0;
}

inline int polytope2(Polytope* pt, Status* status, Obj* obj1, Obj* obj2) {
    double *v1 = status->simplex[0].vert, *v2 = status->simplex[1].vert;
    add3(pt->center, v1, v2);
    scl3(pt->center, pt->center, 0.5);
    double diff[3];
    sub3(diff, v2, v1);
    double value = mjMAX_LIMIT;
    int index = 0;
    for (int i = 0; i < 3; i++) {
        if (mabs(diff[i]) < value) {
            value = mabs(diff[i]);
            index = i;
        }
    }
    double e[3] = {0, 0, 0};
    e[index] = 1;
    double d1[3], d2[3], d3[3];
    cross3(d1, e, diff);
    double R[9];
    rotmat(R, diff);
    mulMatVec3(d2, R, d1);
    mulMatVec3(d3, R, d2);
    int v1i = insertVertex(pt, status->simplex + 0);
    int v2i = insertVertex(pt, status->simplex + 1);
    int v3i = epaSupport(pt, obj1, obj2, d1, norm3(d1));
    int v4i = epaSupport(pt, obj1, obj2, d2, norm3(d2));
    int v5i = epaSupport(pt, obj1, obj2, d3, norm3(d3));
    double* v3 = pt->verts[v3i].vert;
    double* v4 = pt->verts[v4i].vert;
    double* v5 = pt->verts[v5i].vert;
    if (attachFace(pt, v1i, v3i, v4i, 1, 3, 2) < mjMINDIST2) {
        replaceSimplex3(pt, status, v1i, v3i, v4i);
        return polytope3(pt, status, obj1, obj2);
    }
    if (attachFace(pt, v1i, v5i, v3i, 2, 4, 0) < mjMINDIST2) {
        replaceSimplex3(pt, status, v1i, v5i, v3i);
        return polytope3(pt, status, obj1, obj2);
    }
    if (attachFace(pt, v1i, v4i, v5i, 0, 5, 1) < mjMINDIST2) {
        replaceSimplex3(pt, status, v1i, v4i, v5i);
        return polytope3(pt, status, obj1, obj2);
    }
    if (attachFace(pt, v2i, v4i, v3i, 5, 0, 4) < mjMINDIST2) {
        replaceSimplex3(pt, status, v2i, v4i, v3i);
        return polytope3(pt, status, obj1, obj2);
    }
    if (attachFace(pt, v2i, v3i, v5i, 3, 1, 5) < mjMINDIST2) {
        replaceSimplex3(pt, status, v2i, v3i, v5i);
        return polytope3(pt, status, obj1, obj2);
    }
    if (attachFace(pt, v2i, v5i, v4i, 4, 2, 3) < mjMINDIST2) {
        replaceSimplex3(pt, status, v2i, v5i, v4i);
        return polytope3(pt, status, obj1, obj2);
    }
    if (!rayTriangle(v1, v2, v3, v4, v5)) return mjEPA_P2_NONCONVEX;
    for (int i = 0; i < 6; i++) {
        pt->map[i] = pt->faces.data() + i;
        pt->faces[i].index = i;
    }
    pt->nmap = 6;
    return 0;
}

inline int polytope4(Polytope* pt, Status* status, Obj* obj1, Obj* obj2) {
    int v1 = insertVertex(pt, status->simplex + 0);
    int v2 = insertVertex(pt, status->simplex + 1);
    int v3 = insertVertex(pt, status->simplex + 2);
    int v4 = insertVertex(pt, status->simplex + 3);
    add3(pt->center, pt->verts[v1].vert, pt->verts[v2].vert);
    add3(pt->center, pt->center, pt->verts[v3].vert);
    add3(pt->center, pt->center, pt->verts[v4].vert);
    scl3(pt->center, pt->center, 0.25);
    if (attachFace(pt, v1, v2, v3, 1, 3, 2) < mjMINDIST4) {
        replaceSimplex3(pt, status, v1, v2, v3);
        return polytope3(pt, status, obj1, obj2);
    }
    if (attachFace(pt, v1, v4, v2, 2, 3, 0) < mjMINDIST4) {
        replaceSimplex3(pt, status, v1, v4, v2);
        return polytope3(pt, status, obj1, obj2);
    }
    if (attachFace(pt, v1, v3, v4, 0, 3, 1) < mjMINDIST4) {
        replaceSimplex3(pt, status, v1, v3, v4);
        return polytope3(pt, status, obj1, obj2);
    }
    if (attachFace(pt, v4, v3, v2, 2, 0, 1) < mjMINDIST4) {
        replaceSimplex3(pt, status, v4, v3, v2);
        return polytope3(pt, status, obj1, obj2);
    }
    if (!testTetra(pt->verts[v1].vert, pt->verts[v2].vert, pt->verts[v3].vert, pt->verts[v4].vert)) return mjEPA_P4_MISSING_ORIGIN;
    for (int i = 0; i < 4; i++) {
        pt->map[i] = pt->faces.data() + i;
        pt->faces[i].index = i;
    }
    pt->nmap = 4;
    return 0;
}

inline int addEdge(Polytope* pt, int index, int edge) {
    int i = pt->nedges++;
    if (i < pt->maxedges) {
        pt->hedges[i] = edge;
        pt->hindices[i] = index;
        return 1;
    }
    return 0;
}

inline int getEdge(const Face* face, int vertex) {
    int verts[3];
    vexpand(verts, face->verts);
    if (verts[0] == vertex) return 0;
    if (verts[1] == vertex) return 1;
    return 2;
}

inline int horizonRec(Polytope* pt, Face* face, int e) {
    if (dot3(face->v, pt->w) - face->dist2 > mjMINVAL) {
        int verts[3];
        vexpand(verts, face->verts);
        deleteFace(pt, face);
        int ret = 1;
        for (int k = 1; k < 3; k++) {
            int i = (e + k) % 3;
            Face* adjFace = &pt->faces[face->adj[i]];
            if (adjFace->index > -2) {
                int adjEdge = getEdge(adjFace, verts[(i + 1) % 3]);
                int r = horizonRec(pt, adjFace, adjEdge);
                if (r < 0 || (!r && !addEdge(pt, face->adj[i], adjEdge))) ret = -1;
            }
        }
        return ret;
    }
    return 0;
}

inline int horizon(Polytope* pt, Face* face) {
    deleteFace(pt, face);
    int verts[3];
    vexpand(verts, face->verts);
    int ret = 0;
    for (int i = 0; i < 3; i++) {
        Face* adjFace = &pt->faces[face->adj[i]];
        if (adjFace->index > -2) {
            int adjEdge = getEdge(adjFace, verts[(i + 1) % 3]);
            int r = horizonRec(pt, adjFace, adjEdge);
            if (r < 0 || (!r && !addEdge(pt, face->adj[i], adjEdge))) ret = -1;
        }
    }
    return ret;
}

inline double epaWitness(const Polytope* pt, const Face* face, double x1[3], double x2[3]) {
    double lambda[3];
    int verts[3];
    vexpand(verts, face->verts);
    const Vertex* v1 = pt->verts.data() + verts[0];
    const Vertex* v2 = pt->verts.data() + verts[1];
    const Vertex* v3 = pt->verts.data() + verts[2];
    triAffineCoord(lambda, v1->vert, v2->vert, v3->vert, face->v);
    lincomb(x1, lambda, 3, v1->vert1, v2->vert1, v3->vert1, nullptr);
    lincomb(x2, lambda, 3, v1->vert2, v2->vert2, v3->vert2, nullptr);
    return -std::sqrt(face->dist2);
}

inline Face* epa(Status* status, Polytope* pt, Obj* obj1, Obj* obj2) {
    double upper = mjMAX_LIMIT, upper2 = mjMAX_LIMIT, lower2;
    Face *face = nullptr, *pface = nullptr;
    int discrete = 0;
    double tolerance = discrete ? mjMINEPATOL : status->tolerance;
    int k, kmax = status->max_iterations < 1000 ? status->max_iterations : 1000;
    for (k = 0; k < kmax; k++) {
        pface = face;
        lower2 = mjMAX_LIMIT;
        for (int i = 0; i < pt->nmap; i++) {
            if (pt->map[i]->dist2 < lower2) {
                face = pt->map[i];
                lower2 = face->dist2;
            }
        }
        if (lower2 > upper2 || !face) {
            face = pface;
            break;
        }
        if (lower2 <= 0) break;            // MuJoCo warns "EPA: origin lies on affine hull of face"
        double lower = std::sqrt(lower2);
        int wi = epaSupport(pt, obj1, obj2, face->v, lower);
        const Vertex* w = pt->verts.data() + wi;
        double upper_k = dot3(face->v, w->vert) / lower;
        if (upper_k < upper) {
            upper = upper_k;
            upper2 = upper * upper;
        }
        if (upper - lower < tolerance) {
            if (k == 0 && upper < lower - 1e-10) {
                face = nullptr;
                status->epa_status = mjEPA_NOCONTACT;
            }
            break;
        }
        pt->w = w->vert;
        if (horizon(pt, face) < 0) {       // MuJoCo warns "EPA: out of memory for horizon edges"
            face = nullptr;
            break;
        }
        if (pt->nedges < 3) {
            face = nullptr;
            break;
        }
        int nfaces = pt->nfaces, nedges = pt->nedges;
        if (nedges > maxFaces(pt)) break;  // MuJoCo warns "EPA: out of memory for faces"
        int hznIndex = pt->hindices[0], hznEdge = pt->hedges[0];
        Face* hznFace = &pt->faces[hznIndex];
        int hznVerts[3];
        vexpand(hznVerts, hznFace->verts);
        int v1 = hznVerts[hznEdge], v2 = hznVerts[(hznEdge + 1) % 3];
        hznFace->adj[hznEdge] = nfaces;
        double dist2 = attachFace(pt, wi, v2, v1, nfaces + nedges - 1, hznIndex, nfaces + 1);
        if (dist2 == 0) {
            face = nullptr;
            break;
        }
        if (dist2 >= lower2 && dist2 <= upper2) {
            int i = pt->nmap++;
            pt->map[i] = &pt->faces[pt->nfaces - 1];
            pt->map[i]->index = i;
        }
        for (int i = 1; i < nedges; i++) {
            int cur = nfaces + i;
            int next = nfaces + (i + 1) % nedges;
            hznIndex = pt->hindices[i], hznEdge = pt->hedges[i];
            hznFace = &pt->faces[hznIndex];
            int hv2[3];
            vexpand(hv2, hznFace->verts);
            v1 = hv2[hznEdge];
            v2 = hv2[(hznEdge + 1) % 3];
            hznFace->adj[hznEdge] = cur;
            dist2 = attachFace(pt, wi, v2, v1, cur - 1, hznIndex, next);
            if (dist2 == 0) {
                face = nullptr;
                break;
            }
            if (dist2 >= lower2 && dist2 <= upper2) {
                int idx = pt->nmap++;
                pt->map[idx] = &pt->faces[pt->nfaces - 1];
                pt->map[idx]->index = idx;
            }
        }
        pt->nedges = 0;
        if (!pt->nmap || !face) break;
    }
    status->epa_iterations = k;
    if (face) {
        status->dist[0] = epaWitness(pt, face, status->x1, status->x2);
        status->nx = 1;
    } else {
        status->nx = 0;
        status->dist[0] = 0;
    }
    return face;
}

// mjc_ccd for a mesh and a flex element (no sphere / capsule shrinking, one contact, no distance query)
inline double ccd(Status* status, Obj* obj1, Obj* obj2, int max_iterations, double tolerance) {
    copy3(status->x1, obj1->pos);          // mjc_center: geom position
    copy3(status->x2, obj2->center);       // mjc_center: element AABB centre
    status->gjk_iterations = 0;
    status->epa_iterations = 0;
    status->epa_status = mjEPA_NOCONTACT;
    status->tolerance = tolerance;
    status->max_iterations = max_iterations;
    status->max_contacts = 1;
    status->dist_cutoff = 0;
    gjk(status, obj1, obj2);
    if (status->dist[0] <= tolerance && status->nsimplex > 1 && !status->separated) {
        status->dist[0] = 0;
        Polytope pt;
        int N = max_iterations;
        pt.maxfaces = 6 * N;
        pt.maxedges = 24 + (N > 35 ? N - 35 : 0);
        pt.verts.resize(5 + N);
        pt.faces.resize(6 * N);
        pt.map.resize(6 * N);
        pt.hindices.resize(pt.maxedges);
        pt.hedges.resize(pt.maxedges);
        int ret;
        if (status->nsimplex == 2) ret = polytope2(&pt, status, obj1, obj2);
        else if (status->nsimplex == 3) ret = polytope3(&pt, status, obj1, obj2);
        else ret = polytope4(&pt, status, obj1, obj2);
        status->epa_status = ret;
        if (!ret) epa(status, &pt, obj1, obj2);
    }
    return status->dist[0];                // nx is 1 here (no multi-contact)
}

// mjc_ConvexElem -> mjc_penetration for mesh geom g and flex triangle (t1, t2, t3) with radius rt: returns 1 and the contact
// (dist, pos, normal from the geom to the element) when the inflated element and the hull overlap by more than -margin
// (mjc_ccd < 0), else 0. verts: hull vertices in the geom frame (n x 3), gpos / gmat: geom position and rotation (row-major).
inline int mesh_triangle(const double* verts, int nvert, const double gpos[3], const double gmat[9], const double* t1,
                         const double* t2, const double* t3, double rt, double margin, double& dist, double pos[3], double nrm[3],
                         int iterations = 35, double tolerance = 1e-6) {
    Obj o1, o2;
    o1.is_mesh = true;
    o1.mverts = verts;
    o1.nvert = nvert;
    copy3(o1.pos, gpos);
    for (int i = 0; i < 9; i++) o1.mat[i] = gmat[i];
    o1.margin = margin;
    o2.is_mesh = false;
    o2.tv[0] = t1;
    o2.tv[1] = t2;
    o2.tv[2] = t3;
    o2.radius = rt;
    o2.margin = margin;
    // flexelem_aabb centre (mj_flex): 0.5 (max + min) of the vertex coordinates
    for (int k = 0; k < 3; k++) {
        double mn = t1[k], mx = t1[k];
        if (t2[k] < mn) mn = t2[k];
        if (t2[k] > mx) mx = t2[k];
        if (t3[k] < mn) mn = t3[k];
        if (t3[k] > mx) mx = t3[k];
        o2.center[k] = 0.5 * (mx + mn);
    }
    Status st;
    double d = ccd(&st, &o1, &o2, iterations, tolerance);
    if (!(d < 0) || st.nx < 1) return 0;
    dist = margin + st.dist[0];
    pos[0] = st.x1[0] + st.x2[0];
    pos[1] = st.x1[1] + st.x2[1];
    pos[2] = st.x1[2] + st.x2[2];
    scl3(pos, pos, 0.5);
    sub3(nrm, st.x1, st.x2);
    double nn = norm3(nrm);                // mju_normalize3
    if (nn < mjMINVAL) {
        nrm[0] = 1; nrm[1] = 0; nrm[2] = 0;
    } else {
        double inv = 1 / nn;
        nrm[0] *= inv; nrm[1] *= inv; nrm[2] *= inv;
    }
    return 1;
}

}  // namespace ccd
}  // namespace mjc
