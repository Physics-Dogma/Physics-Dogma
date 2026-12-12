// Elastic forces per unit contact area. Kn is fixed by a 30 N flat pad
// compressing the collision shell by 0.10 mm over its measured 17.5 x 17.6 mm face.
#pragma once
#include <array>
#include <map>
#include <Eigen/Geometry>

struct PenaltyHistory {
    Eigen::Matrix3d surface_frame;
    Eigen::Vector3d normal;
    Eigen::Vector3d extension;
    double load;
};
using PenaltyID = std::array<int,4>;

inline Eigen::Vector3d transport_extension(const PenaltyHistory& old,
                                          const Eigen::Matrix3d& frame,
                                          const Eigen::Vector3d& normal) {
    const Eigen::Matrix3d spin = frame * old.surface_frame.transpose();
    const Eigen::Vector3d previous = spin * old.normal;
    if(previous.dot(normal) < 0.) return Eigen::Vector3d::Zero();
    const Eigen::Quaterniond tilt = Eigen::Quaterniond::FromTwoVectors(previous, normal);
    Eigen::Vector3d transported = tilt * (spin * old.extension);
    return transported - normal * normal.dot(transported);
}

struct PenaltyPoint {
    PenaltyID id;
    Eigen::Matrix3d frame;
    Eigen::Vector3d extension;
    double kn, kt, limit;
};
