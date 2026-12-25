#pragma once

#include <Eigen/Core>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>

namespace robot_identification_pinocchio {

// Coefficients in model joint order. Empty vectors mean zero. Drive inertia
// is additive to any armature already included in the Pinocchio model.
struct DriveTerms {
    Eigen::VectorXd drive_inertia;
    Eigen::VectorXd viscous;
    Eigen::VectorXd coulomb;
    Eigen::VectorXd bias;
    double coulomb_velocity_deadband{0.};
};

// One preallocated workspace per control loop and payload configuration.
// Construct outside the loop. Inputs and output follow model order, with one
// scalar coordinate per joint. Never share a workspace across concurrent calls.
// Updates return false and leave output unchanged on bad sizes or nonfinite
// inputs/results. The caller owns saturation and fallback policy.
class Feedforward {
public:
    explicit Feedforward(const pinocchio::Model& model, DriveTerms drive = {});

    // Static holding effort in the model's gravity field.
    [[nodiscard]] bool Gravity(const Eigen::VectorXd& q, Eigen::VectorXd& effort);

    // Viscous and Coulomb terms only.
    [[nodiscard]] bool Friction(const Eigen::VectorXd& v, Eigen::VectorXd& effort);

    // RNEA plus the supplied drive inertia, friction and constant bias.
    [[nodiscard]] bool Compute(const Eigen::VectorXd& q,
                               const Eigen::VectorXd& v,
                               const Eigen::VectorXd& a,
                               Eigen::VectorXd& effort);

    [[nodiscard]] const pinocchio::Model& model() const noexcept { return model_; }

private:
    double FrictionAt(int joint, double velocity) const;
    pinocchio::Model model_;
    pinocchio::Data data_;
    DriveTerms drive_;
    Eigen::VectorXd scratch_;
};

}  // namespace robot_identification_pinocchio
