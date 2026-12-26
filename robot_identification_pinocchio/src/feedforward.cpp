#include "robot_identification_pinocchio/feedforward.h"

#include <cmath>
#include <pinocchio/algorithm/rnea.hpp>
#include <stdexcept>
#include <utility>

namespace robot_identification_pinocchio {
Feedforward::Feedforward(const pinocchio::Model& model, DriveTerms drive)
    : model_(model), data_(model_), drive_(std::move(drive)), scratch_(model_.nv) {
    if (model_.nq < 1 || model_.nq != model_.nv || !model_.gravity.toVector().allFinite()) {
        throw std::invalid_argument("expected a fixed-base model with finite gravity");
    }
    for (auto* values : {&drive_.drive_inertia, &drive_.viscous, &drive_.coulomb, &drive_.bias}) {
        if (values->size() == 0) values->setZero(model_.nv);
        if (values->size() != model_.nv || !values->allFinite() ||
            (values != &drive_.bias && values->minCoeff() < 0.)) {
            throw std::invalid_argument("invalid drive coefficients");
        }
    }
    if (!std::isfinite(drive_.coulomb_velocity_deadband) || drive_.coulomb_velocity_deadband < 0.) {
        throw std::invalid_argument("invalid Coulomb deadband");
    }
    for (int i = 1; i < model_.njoints; ++i) {
        const auto& joint = model_.joints[i];
        if (joint.nq() != 1 || joint.nv() != 1 || joint.idx_q() != i - 1 || joint.idx_v() != i - 1) {
            throw std::invalid_argument("expected one scalar coordinate per joint in model order");
        }
    }
}

bool Feedforward::Gravity(const Eigen::VectorXd& q, Eigen::VectorXd& effort) {
    if (q.size() != model_.nq || effort.size() != model_.nv || !q.allFinite()) return false;
    const auto& gravity = pinocchio::computeGeneralizedGravity(model_, data_, q);
    if (!gravity.allFinite()) return false;
    effort = gravity;
    return true;
}

double Feedforward::FrictionAt(int joint, double velocity) const {
    const double sign = std::abs(velocity) <= drive_.coulomb_velocity_deadband ? 0. : std::copysign(1., velocity);
    return drive_.viscous[joint] * velocity + drive_.coulomb[joint] * sign;
}

bool Feedforward::Friction(const Eigen::VectorXd& v, Eigen::VectorXd& effort) {
    if (v.size() != model_.nv || effort.size() != model_.nv || !v.allFinite()) return false;
    for (int i = 0; i < model_.nv; ++i) scratch_[i] = FrictionAt(i, v[i]);
    if (!scratch_.allFinite()) return false;
    effort = scratch_;
    return true;
}

bool Feedforward::Compute(const Eigen::VectorXd& q,
                          const Eigen::VectorXd& v,
                          const Eigen::VectorXd& a,
                          Eigen::VectorXd& effort) {
    if (q.size() != model_.nq || v.size() != model_.nv || a.size() != model_.nv || effort.size() != model_.nv ||
        !q.allFinite() || !v.allFinite() || !a.allFinite())
        return false;
    scratch_ = pinocchio::rnea(model_, data_, q, v, a);
    for (int i = 0; i < model_.nv; ++i)
        scratch_[i] += drive_.drive_inertia[i] * a[i] + FrictionAt(i, v[i]) + drive_.bias[i];
    if (!scratch_.allFinite()) return false;
    effort = scratch_;
    return true;
}
}  // namespace robot_identification_pinocchio
