#include "robot_identification_pinocchio/feedforward.h"

#include <cmath>
#include <limits>
#include <pinocchio/multibody/joint/joint-revolute.hpp>
#include <pinocchio/multibody/joint/joint-translation.hpp>
#include <stdexcept>

namespace {
using robot_identification_pinocchio::Feedforward;

void Check(bool ok) {
    if (!ok) throw std::runtime_error("feedforward test failed");
}

pinocchio::Model Pendulum(double mass) {
    pinocchio::Model model;
    model.gravity.linear() = Eigen::Vector3d(0., 0., -9.81);
    const auto joint = model.addJoint(0, pinocchio::JointModelRY(), pinocchio::SE3::Identity(), "pitch");
    model.appendBodyToJoint(joint, pinocchio::Inertia(mass, Eigen::Vector3d(.5, 0., 0.), Eigen::Matrix3d::Identity()));
    return model;
}
}  // namespace

int main() {
    auto source = Pendulum(2.);
    Feedforward loaded(source);
    source.gravity.setZero();
    Feedforward light(Pendulum(1.));
    Eigen::VectorXd q(1), tau(1);
    for (int i = 0; i < 1000; ++i) {
        q[0] = .01 * i;
        Check(loaded.Gravity(q, tau));
        Check(std::abs(tau[0] + 9.81 * std::cos(q[0])) < 1e-12);
        Check(light.Gravity(q, tau));
        Check(std::abs(tau[0] + 4.905 * std::cos(q[0])) < 1e-12);
    }
    Eigen::VectorXd wrong = Eigen::VectorXd::Ones(2);
    tau[0] = 42.;
    Check(!loaded.Gravity(wrong, tau) && tau[0] == 42.);
    Check(!loaded.Gravity(q, wrong) && wrong.isOnes());
    q[0] = std::numeric_limits<double>::quiet_NaN();
    Check(!loaded.Gravity(q, tau) && tau[0] == 42.);
    robot_identification_pinocchio::DriveTerms drive;
    drive.drive_inertia = Eigen::VectorXd::Constant(1, .2);
    drive.viscous = Eigen::VectorXd::Constant(1, .3);
    drive.coulomb = Eigen::VectorXd::Constant(1, .4);
    drive.bias = Eigen::VectorXd::Constant(1, -.5);
    drive.coulomb_velocity_deadband = .01;
    Feedforward motor(Pendulum(2.), drive);
    Eigen::VectorXd v(1), a(1);
    q[0] = .25;
    a[0] = 3.;
    for (double speed : {-2., -.01, 0., .01, 2.}) {
        v[0] = speed;
        const double expected = .3 * speed + (speed < -.01 ? -.4 : speed > .01 ? .4 : 0.);
        Check(motor.Friction(v, tau) && std::abs(tau[0] - expected) < 1e-12);
        Check(motor.Compute(q, v, a, tau));
        Check(std::abs(tau[0] - ((1.5 + .2) * a[0] - 9.81 * std::cos(q[0]) + expected - .5)) < 1e-12);
    }
    Check(motor.Gravity(q, tau) && std::abs(tau[0] + 9.81 * std::cos(q[0])) < 1e-12);
    tau[0] = 42.;
    v[0] = std::numeric_limits<double>::infinity();
    Check(!motor.Friction(v, tau) && tau[0] == 42.);
    Check(!motor.Compute(q, v, a, tau) && tau[0] == 42.);
    Check(!motor.Compute(q, q, wrong, tau) && tau[0] == 42.);
    drive.coulomb[0] = -1.;
    try {
        Feedforward rejected(Pendulum(1.), drive);
        return 1;
    } catch (const std::invalid_argument&) {
    }
    pinocchio::Model invalid;
    invalid.addJoint(0, pinocchio::JointModelTranslation(), pinocchio::SE3::Identity(), "xyz");
    try {
        Feedforward rejected(invalid);
        return 1;
    } catch (const std::invalid_argument&) {
        return 0;
    }
}
