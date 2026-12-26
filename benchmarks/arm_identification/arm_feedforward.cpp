// Batch adapter for compare_tracking.py. Input rows follow the named URDF
// joints and contain drive inertia, viscous friction, then (q, v, a) samples.
#include <robot_identification_pinocchio/feedforward.h>

#include <pinocchio/parsers/urdf.hpp>

#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void Read(Eigen::VectorXd& row) {
    for (Eigen::Index i = 0; i < row.size(); ++i) {
        if (!(std::cin >> row[i])) {
            throw std::runtime_error("invalid or incomplete feedforward input");
        }
    }
}

void Run(int argc, char** argv) {
    if (argc < 3) {
        throw std::invalid_argument("expected URDF and ordered joint names");
    }
    pinocchio::Model model;
    pinocchio::urdf::buildModel(argv[1], model);
    model.gravity.linear() = Eigen::Vector3d(0., 0., -9.81);
    const int n = argc - 2;
    if (model.njoints != n + 1 || model.nq != n || model.nv != n) {
        throw std::invalid_argument("expected one scalar joint per name");
    }
    for (int i = 0; i < n; ++i) {
        if (model.names[i + 1] != argv[i + 2]) {
            throw std::invalid_argument("unexpected joint order at " + model.names[i + 1]);
        }
    }
    robot_identification_pinocchio::DriveTerms drive;
    drive.drive_inertia.resize(n);
    drive.viscous.resize(n);
    Read(drive.drive_inertia);
    Read(drive.viscous);
    robot_identification_pinocchio::Feedforward controller(model, drive);
    Eigen::VectorXd q(n), v(n), a(n), gravity(n), friction(n), full(n);
    std::cout << std::setprecision(17);
    while (std::cin >> std::ws && !std::cin.eof()) {
        Read(q);
        Read(v);
        Read(a);
        if (!controller.Gravity(q, gravity) || !controller.Friction(v, friction) ||
            !controller.Compute(q, v, a, full)) {
            throw std::runtime_error("feedforward calculation failed");
        }
        for (const auto* terms : {&gravity, &friction, &full}) {
            for (int i = 0; i < n; ++i) {
                std::cout << (*terms)[i] << ' ';
            }
        }
        std::cout << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        Run(argc, argv);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
