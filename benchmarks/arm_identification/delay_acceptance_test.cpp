#include "delay_acceptance.h"

#include <iostream>
#include <stdexcept>

namespace {
using robot_identification::RegressionProblem;

void Require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

RegressionProblem Trace(int samples, int offset) {
    RegressionProblem trace;
    trace.sample_count = samples;
    trace.dof = 2;
    const int rows = samples * 2;
    trace.observation = Eigen::VectorXd::LinSpaced(rows, offset, offset + rows - 1);
    trace.row_weights = trace.observation.array() + 1.;
    trace.regressor = Eigen::MatrixXd::Ones(rows, 2);
    trace.regressor.col(1) = trace.observation;
    return trace;
}

void CheckFolds() {
    const auto a = Trace(3, 0);
    const auto b = Trace(4, 10);
    const auto even = arm_identification::DelayFold(a, b, 0);
    const auto odd = arm_identification::DelayFold(a, b, 1);
    Require(even.sample_count == 4 && odd.sample_count == 3, "unexpected fold sizes");
    Eigen::VectorXd expected_even(8), expected_odd(6);
    expected_even << 0, 1, 4, 5, 10, 11, 14, 15;
    expected_odd << 2, 3, 12, 13, 16, 17;
    Require(even.observation == expected_even && odd.observation == expected_odd, "joint blocks split or misplaced");
    for (const auto* fold : {&even, &odd}) {
        Require(fold->dof == 2 && fold->regressor.col(1) == fold->observation, "regressor rows misplaced");
        Require((fold->row_weights.array() == fold->observation.array() + 1.).all(), "row weights misplaced");
    }

    // Predict even samples with the odd intercept and vice versa.
    Eigen::VectorXd expected(6);
    expected << -10, -9, 1, 2, -6, -5;
    const auto residual = arm_identification::CrossFitResidual(a, Eigen::Vector2d(1., 0.), Eigen::Vector2d(10., 0.));
    Require(residual == expected, "wrong prediction fold or residual order");
}

void CheckGains() {
    using namespace arm_identification;
    const auto losses = Eigen::VectorXd::LinSpaced(66, 0., 65.);
    const auto blocks = BlockLosses(losses, 33);
    Require(std::abs(blocks.mean() - losses.mean()) < 1.e-12, "unequal block sizes changed mean loss");
    const PairedLoss trial{LossBlocks::Zero(), LossBlocks::Zero()};
    const PairedLoss zero{LossBlocks::Ones(), LossBlocks::Constant(3.)};
    const auto gain = CompareLosses(zero, trial);
    Require(gain.baseline == 1. && gain.optimized == 3. && gain.standard_error == 0., "incorrect gain");
    // One block out of 32 changes by 32 on one motion. The standard
    // error of its mean is 1, with half weight in the combined mean.
    PairedLoss sparse = trial;
    sparse.optimized[0] = kDelayBlocks;
    const auto single = CompareLosses(sparse, trial);
    Require(std::abs(single.standard_error - .5) < 1.e-12, "wrong scale for paired error");
    Require(gain.supports(1000., 998.), "consistent small gain rejected");
    Require(!PairedGain{10., 0., 0.}.supports(100., 95.), "one-sided gain accepted");
    Require(!PairedGain{3., 3., 1.}.supports(1000., 997.), "gain at error threshold accepted");
}
}  // namespace

int main() {
    try {
        CheckFolds();
        CheckGains();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
