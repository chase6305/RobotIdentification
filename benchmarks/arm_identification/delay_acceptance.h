#pragma once

#include <robot_identification/identification.h>

#include <Eigen/Core>
#include <cmath>
#include <stdexcept>

namespace arm_identification {

enum class DelayAcceptance { Relative, Paired, CrossFit };

// Each fold spans both training motions. Move whole joint blocks together
// so no torque from the validation instant enters its regression.
inline robot_identification::RegressionProblem DelayFold(const robot_identification::RegressionProblem& baseline,
                                                         const robot_identification::RegressionProblem& optimized,
                                                         std::size_t parity) {
    if (parity > 1 || baseline.dof != optimized.dof || baseline.regressor.cols() != optimized.regressor.cols())
        throw std::invalid_argument("incompatible delay fold inputs");
    robot_identification::RegressionProblem fold;
    fold.dof = baseline.dof;
    fold.sample_count = (baseline.sample_count + 1 - parity) / 2 + (optimized.sample_count + 1 - parity) / 2;
    const Eigen::Index rows = fold.sample_count * fold.dof;
    fold.regressor.resize(rows, baseline.regressor.cols());
    fold.observation.resize(rows);
    fold.row_weights.resize(rows);
    Eigen::Index target = 0;
    for (const auto* source : {&baseline, &optimized}) {
        for (std::size_t i = parity; i < source->sample_count; i += 2) {
            const Eigen::Index first = i * fold.dof;
            fold.regressor.middleRows(target, fold.dof) = source->regressor.middleRows(first, fold.dof);
            fold.observation.segment(target, fold.dof) = source->observation.segment(first, fold.dof);
            fold.row_weights.segment(target, fold.dof) = source->row_weights.segment(first, fold.dof);
            target += fold.dof;
        }
    }
    return fold;
}

// Retain chronological order, including an unmatched last sample.
inline Eigen::VectorXd CrossFitResidual(const robot_identification::RegressionProblem& problem,
                                        const Eigen::VectorXd& even_fit,
                                        const Eigen::VectorXd& odd_fit) {
    Eigen::VectorXd residual = problem.observation;
    for (std::size_t i = 0; i < problem.sample_count; ++i) {
        const Eigen::Index first = i * problem.dof;
        residual.segment(first, problem.dof).noalias() -=
            problem.regressor.middleRows(first, problem.dof) * (i % 2 == 0 ? odd_fit : even_fit);
    }
    return residual;
}

inline constexpr int kDelayBlocks = 32;
inline constexpr double kRelativeMinimumImprovement = .02;
inline constexpr double kPairedMinimumImprovement = .005;
inline constexpr double kDelayErrorMultiplier = 3.;
using LossBlocks = Eigen::Matrix<double, kDelayBlocks, 1>;

struct PairedLoss {
    LossBlocks baseline;
    LossBlocks optimized;
};

inline void RequireDelayBlocks(Eigen::Index samples) {
    if (samples < kDelayBlocks)
        throw std::invalid_argument("block comparison requires at least 32 samples per trajectory");
}

// Keep all joints of a sample together. Scaling the block sums this way
// preserves the full-trace mean when block sizes differ by one sample.
inline LossBlocks BlockLosses(const Eigen::VectorXd& losses, Eigen::Index samples) {
    RequireDelayBlocks(samples);
    const Eigen::Index dof = losses.size() / samples;
    LossBlocks blocks;
    for (int i = 0; i < kDelayBlocks; ++i) {
        const auto first = (samples * i / kDelayBlocks) * dof;
        const auto end = (samples * (i + 1) / kDelayBlocks) * dof;
        blocks[i] = losses.segment(first, end - first).sum() * (static_cast<double>(kDelayBlocks) / losses.size());
    }
    return blocks;
}

struct PairedGain {
    double baseline;
    double optimized;
    double standard_error;

    // Both trajectories must improve. Only gains below the usual relative
    // threshold need extra evidence from the paired block differences.
    [[nodiscard]] bool supports(double zero_loss, double trial_loss) const {
        if (baseline <= 0. || optimized <= 0.) return false;
        return trial_loss <= (1. - kRelativeMinimumImprovement) * zero_loss ||
               zero_loss - trial_loss > kDelayErrorMultiplier * standard_error;
    }
};

// Compare each block with the same observations at zero shift. Estimate
// the variation separately on each trajectory, then combine the two
// equal-weight means. This is a screening heuristic, not a confidence test.
inline PairedGain CompareLosses(const PairedLoss& zero, const PairedLoss& trial) {
    const LossBlocks a = zero.baseline - trial.baseline;
    const LossBlocks b = zero.optimized - trial.optimized;
    const double first = a.mean();
    const double second = b.mean();
    const double error =
        .5 * std::hypot((a.array() - first).matrix().stableNorm(), (b.array() - second).matrix().stableNorm()) /
        std::sqrt(kDelayBlocks * (kDelayBlocks - 1.));
    if (!std::isfinite(first) || !std::isfinite(second) || !std::isfinite(error))
        throw std::runtime_error("paired delay loss comparison is non-finite");
    return {first, second, error};
}

}  // namespace arm_identification
