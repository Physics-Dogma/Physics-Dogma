#pragma once
#include <Eigen/SparseCholesky>
#include <map>

struct PDState {
    struct Element {
        Eigen::Vector3d du, dv;
        double area;
    };
    using Key = std::array<int,5>;
    std::vector<Element> elements;
    Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> factor;
    std::map<Key,Eigen::Vector3d> old_impulses;
    double h=0, warp=0, weft=0, shear=0;
    int outer_limit=1000, inner_limit=180;
    double position_tol=0.2e-6, impulse_force_tol=2e-3;
    double lipschitz=4;
    int last_contact_iterations=0;
    double last_position_change=0, last_force_residual=0;
};
