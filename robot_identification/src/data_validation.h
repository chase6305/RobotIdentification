#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <string>
#include <vector>

namespace robot_identification {

struct Sample;

namespace detail {

bool ValidateSample(const Sample& sample, std::size_t dof, double previous_time, std::string* reason);

bool ValidateRawInputs(const std::vector<std::string>& joint_names,
                       const Eigen::VectorXd& time_seconds,
                       const Eigen::MatrixXd& position,
                       const Eigen::MatrixXd& torque,
                       std::string* reason);

}  // namespace detail
}  // namespace robot_identification
