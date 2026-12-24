#pragma once

#include <Eigen/Core>
#include <cmath>
#include <stdexcept>

namespace arm_identification {

inline constexpr int kDelayBlocks = 32;
inline constexpr double kRelativeMinimumImprovement = .02;
inline constexpr double kPairedMinimumImprovement = .005;
inline constexpr double kDelayErrorMultiplier = 3.;
using LossBlocks = Eigen::Matrix<double, kDelayBlocks, 1>;

struct PairedLoss {
    LossBlocks baseline;
    LossBlocks optimized;
};

// Keep all joints of a sample together. Scaling the block sums this way
// preserves the full-trace mean when block sizes differ by one sample.
inline LossBlocks BlockLosses(const Eigen::VectorXd& losses, Eigen::Index samples) {
    if (samples < kDelayBlocks)
        throw std::invalid_argument("paired delay search requires at least 32 samples per trajectory");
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

    // Both transfers must improve. Only gains below the usual relative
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
