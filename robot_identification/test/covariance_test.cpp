#include <cmath>
#include <stdexcept>

#include "robot_identification/identification.h"

namespace {
void RequireNear(const Eigen::MatrixXd& actual, const Eigen::MatrixXd& expected) {
    if (actual.rows() != expected.rows() || actual.cols() != expected.cols() || !actual.allFinite() ||
        !actual.isApprox(expected, 2e-13)) {
        throw std::runtime_error("covariance does not retain the analytically observable directions");
    }
}

void TestRidgeDirections() {
    using namespace robot_identification;
    RegressionProblem problem;
    problem.sample_count = 4;
    problem.dof = 1;
    problem.regressor = Eigen::MatrixXd::Zero(4, 3);
    problem.regressor.col(0).setOnes();
    problem.observation = Eigen::Vector4d(1., 1., 3., 3.);
    problem.row_weights = Eigen::Vector4d::Ones();
    SolverOptions options;
    options.ridge = 1.;
    const auto check = [&](std::size_t measured_rank, const Eigen::Vector3d& parameters,
                           const Eigen::Matrix3d& covariance) {
        const auto result = Solve(problem, options);
        if (result.rank != measured_rank || !result.parameters.isApprox(parameters, 5e-13))
            throw std::runtime_error("ridge hid the measured rank or changed the fit");
        RequireNear(result.covariance, covariance);
    };
    // A' A + ridge I is diagonal (5, 1, 1). The residual variance uses
    // four measurements minus the measured rank, giving 116/75.
    Eigen::Matrix3d expected = Eigen::Matrix3d::Zero();
    expected.diagonal() << 116. / 375., 116. / 75., 116. / 75.;
    check(1, Eigen::Vector3d(1.6, 0., 0.), expected);

    // Positive ridge need not retain every direction at the chosen threshold.
    options.ridge = 1e-24;
    expected.setZero();
    expected(0, 0) = 1. / 3.;
    check(1, Eigen::Vector3d(2., 0., 0.), expected);

    options.ridge = 1.;
    options.relative_rank_tolerance = 2.;
    check(0, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Zero());

    // No measured direction is observable, while ridge retains three modes.
    options.relative_rank_tolerance = 1e-10;
    problem.regressor.setZero();
    check(0, Eigen::Vector3d::Zero(), 5. * Eigen::Matrix3d::Identity());
}
void TestQrReduction() {
    using namespace robot_identification;
    RegressionProblem problem;
    constexpr int rows = 513;
    problem.sample_count = rows;
    problem.dof = 1;
    problem.regressor.resize(rows, 4);
    problem.observation.resize(rows);
    problem.row_weights.resize(rows);
    for (int row = 0; row < rows; ++row) {
        const double x = row * .017;
        problem.regressor.row(row) << 1., x, std::sin(x), std::cos(x);
        problem.observation[row] = .3 + 1.2 * x - std::sin(x) + .05 * std::cos(3. * x);
        problem.row_weights[row] = 1. + (row % 5) * .25;
    }
    problem.observation[210] += 11.;
    for (bool deficient : {false, true}) {
        if (deficient) problem.regressor.col(3) = 2. * problem.regressor.col(2);
        for (double delta : {0., .25}) {
            SolverOptions options;
            options.huber_delta = delta;
            options.max_iterations = 3;
            const auto direct = Solve(problem, options);
            const auto reduced = SolveWithQrReduction(problem, options);
            if (reduced.rank != (deficient ? 3u : 4u) || reduced.rank != direct.rank ||
                reduced.converged != direct.converged || reduced.iterations != direct.iterations ||
                !reduced.parameters.isApprox(direct.parameters, 1e-11) ||
                !reduced.predicted.isApprox(direct.predicted, 1e-11) ||
                !reduced.residual.isApprox(direct.residual, 1e-11) ||
                !reduced.final_row_weights.isApprox(direct.final_row_weights, 1e-11) ||
                !reduced.covariance.isApprox(direct.covariance, 1e-11) ||
                std::abs(reduced.rmse - direct.rmse) > 1e-12 ||
                std::abs(reduced.max_absolute_error - direct.max_absolute_error) > 1e-12 ||
                (deficient ? !std::isinf(reduced.condition_number)
                           : std::abs(reduced.condition_number - direct.condition_number) > 1e-10))
                throw std::runtime_error("QR reduction changed measured-data fit or diagnostics");
        }
    }
    // No direction is observable if every column is zero.
    const auto original = problem.regressor;
    problem.regressor.setZero();
    const auto zero = SolveWithQrReduction(problem);
    if (zero.rank != 0 || !zero.parameters.isZero() || !zero.covariance.isZero() ||
        !std::isinf(zero.condition_number) || zero.residual != problem.observation)
        throw std::runtime_error("zero regressor acquired a spurious direction");
    problem.regressor = original;

    // Ridge, square and underdetermined problems retain the original path.
    for (int n : {rows, 4, 3}) {
        problem.sample_count = n;
        problem.regressor.conservativeResize(n, 4);
        problem.row_weights.conservativeResize(n);
        problem.observation.conservativeResize(n);
        SolverOptions options;
        options.ridge = n == rows ? .1 : 0.;
        const auto direct = Solve(problem, options);
        const auto reduced = SolveWithQrReduction(problem, options);
        if (direct.parameters != reduced.parameters || direct.covariance != reduced.covariance ||
            direct.rank != reduced.rank)
            throw std::runtime_error("unexpected QR reduction for a ridge or non-tall problem");
    }
}

}  // namespace

int main() {
    TestRidgeDirections();
    TestQrReduction();
    robot_identification::RegressionProblem problem;
    problem.sample_count = 4;
    problem.dof = 1;
    problem.row_weights = Eigen::Vector4d(4, 9, 1, 1);
    problem.regressor = Eigen::MatrixXd::Zero(4, 2);
    problem.regressor(0, 0) = 1;
    problem.regressor(1, 1) = 1e-8;
    problem.observation = Eigen::Vector4d(0, 0, 1, -1);
    Eigen::Matrix2d expected = Eigen::Matrix2d::Zero();
    expected(0, 0) = 0.25;
    expected(1, 1) = 1.0 / 9e-16;
    const auto ordinary = robot_identification::Solve(problem);
    if (ordinary.rank != 2) throw std::runtime_error("weak direction was not observable");
    RequireNear(ordinary.covariance, expected);

    robot_identification::SolverOptions options;
    options.ridge = 1e-14;
    expected(0, 0) = 1.0 / (4.0 + options.ridge);
    expected(1, 1) = 1.0 / (9e-16 + options.ridge);
    RequireNear(robot_identification::Solve(problem, options).covariance, expected);

    Eigen::Matrix2d rotation;
    rotation << 0.6, -0.8, 0.8, 0.6;
    problem.regressor = (problem.regressor * rotation).eval();
    RequireNear(robot_identification::Solve(problem, options).covariance, rotation.transpose() * expected * rotation);

    // With no ridge, a truncated direction has the minimum-norm pseudoinverse
    // convention. A finite covariance is not evidence of full observability.
    problem.regressor = Eigen::MatrixXd::Zero(4, 2);
    problem.regressor(0, 0) = 1;
    const auto deficient = robot_identification::Solve(problem);
    expected.setZero();
    expected(0, 0) = (2.0 / 3.0) / 4.0;
    if (deficient.rank != 1) throw std::runtime_error("rank deficiency was hidden");
    RequireNear(deficient.covariance, expected);

    for (double scale : {1e-150, 1.0, 1e150, 1e200}) {
        problem.regressor = Eigen::MatrixXd::Constant(4, 1, scale);
        problem.row_weights.setOnes();
        const auto result = robot_identification::Solve(problem);
        const double standard_error = std::sqrt(2.0 / 3.0) / (2.0 * scale);
        const double variance = standard_error * standard_error;
        if (std::abs(result.covariance(0, 0) - variance) > std::abs(variance) * 2e-13) {
            throw std::runtime_error("representable covariance changed with regressor scale");
        }
    }
    // The projected observation is representable, but the first
    // Householder update would multiply 1.6e308 by 1.5.
    problem.regressor = Eigen::MatrixXd::Constant(4, 1, 1e307);
    problem.observation = Eigen::Vector4d(1.6e308, 0., 0., 0.);
    const auto extreme = robot_identification::SolveWithQrReduction(problem);
    if (extreme.rank != 1 || !extreme.parameters.allFinite() || !extreme.covariance.allFinite() ||
        std::abs(extreme.parameters[0] - 4.) > 1e-13 || std::abs(extreme.covariance(0, 0) - 16.) > 1e-12)
        throw std::runtime_error("QR projection lost a representable solution");

    // Uniform row-weight scaling cancels between residual variance and
    // information. Neither intermediate must erase a representable covariance.
    for (double scale : {1e-100, 1.0, 1e100}) {
        problem.regressor = Eigen::MatrixXd::Constant(4, 1, scale);
        problem.observation = Eigen::Vector4d(scale, -scale, scale, -scale);
        for (double weight : {1e-300, 1.0, 1e300}) {
            problem.row_weights.setConstant(weight);
            for (const auto& result :
                 {robot_identification::Solve(problem), robot_identification::SolveWithQrReduction(problem)}) {
                if (result.rank != 1 || std::abs(result.covariance(0, 0) - 1.0 / 3.0) > 1e-13) {
                    throw std::runtime_error("uniform weights changed representable covariance");
                }
            }
        }
    }
    return 0;
}
