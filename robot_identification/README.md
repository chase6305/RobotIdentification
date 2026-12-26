# robot_identification

C++17/Eigen building blocks for offline robot parameter identification. The core
supports arbitrary DoF and named joints and is independent of ROS, controllers,
robot brands and model generators. It builds with CMake or colcon.

任意自由度的离线辨识核心；仅依赖 C++17/Eigen，不依赖 ROS、控制器或具体机器人。
[中文算法、数据契约和参考项目](../docs/parameter-identification.md)提供公式与数值假设；
版本变化统一记录在 [CHANGELOG](../CHANGELOG.md)。

The model is linear in the backend's parameters:

```text
tau[k] = Y(q[k], dq[k], ddq[k], context[k]) * beta + error[k]
```

`RegressorBackend` constructs `Y` and declares parameter names and count. It can
wrap Pinocchio, generated code or a vendor model. `JointActuatorRegressor` adds
optional drive inertia, viscous/Coulomb friction and torque bias columns.

## Build and run / 构建与运行

Requires Eigen >=3.3.1, CMake >=3.15 and a C++17 library with floating-point
`std::from_chars` support, verified with GCC 11/libstdc++.

```bash
cmake -S robot_identification -B /tmp/robot-identification \
  -DBUILD_TESTING=ON -DROBOT_IDENTIFICATION_BUILD_EXAMPLES=ON
cmake --build /tmp/robot-identification --parallel 2
cmake -E chdir /tmp/robot-identification ctest --output-on-failure
/tmp/robot-identification/generic_regressor_example
/tmp/robot-identification/identification_design_example
```

Installed consumers use `find_package(robot_identification REQUIRED)` and
`robot_identification::robot_identification`. When Python and the sibling tools
are present, CTest also checks Python/C++ CSV interchange without ROS.
Examples use synthetic data and do not supply hardware parameters.

## Source layout / 源码职责

| File | Responsibility / 职责 |
|---|---|
| `data_validation.cpp` | Dataset and regression contracts / 数据与回归问题的校验 |
| `identification.cpp` | Regression assembly, actuator composition and mass-matrix validation / 模型接口与物理验证 |
| `preprocessing.cpp` | Centered smoothing and nonuniform differentiation / 中心平滑与非均匀差分 |
| `trajectory.cpp` | Harmonic evaluation, conservative bounds and limit checks / 谐波轨迹与限值校验 |
| `dataset_csv.cpp` | Raw/processed CSV parsing and writing / 原始与处理后数据的 CSV 读写 |
| `solver.cpp` | WLS, ridge, Huber iteration, rank diagnostics, covariance and residual metrics / 求解与不确定性 |
| `base_parameters.cpp` | QR basis, dependency reconstruction and parameter coordinates / 基参数与坐标映射 |
| `experiment_design.cpp` | Information scoring and constrained coefficient search / 激励评价与受限搜索 |

CSV and solver implementations depend on data validation, rather than on each
other or the trajectory implementation. Solver workspaces stay private to one
solve. Shared name/raw-buffer checks use private headers under `src/`.

## Data and CSV / 数据与 CSV

```text
raw:       time_s,q/<joint>...,tau/<joint>...
processed: time_s,q/<joint>...,dq/<joint>...,ddq/<joint>...,tau/<joint>...
```

Names must be unique, nonempty and contain no commas or newlines. Every signal
group uses the same joint order; values are finite and timestamps strictly
increase. Quoting and escaping are not interpreted. Readers accept LF/CRLF/CR,
blank lines and a final row without a newline; writers use LF and the classic
locale. Leading ASCII whitespace, explicit signs and `0x` numbers are accepted;
trailing junk, overflow and nonzero values that underflow to zero are rejected.
Representable subnormals and signed zero round-trip exactly.
Short numeric rows try exact decimal conversion for integers with one or two digits before the general parser;
row length only selects the strategy. Raw imports use checked header and row
invariants; processed imports retain final dataset validation. Raw imports need at least three samples,
and processed imports need at least one.
The streaming `dataset_inspect` tool requires at least three samples in either format.

`WriteGeneratedDatasetCsv` accepts joint names, a row count, a callback and an
output path. The callback fills a reusable `Sample` for each zero-based index.
Populate the timestamp and all four vectors on every call. The writer checks
each row against the same rules as `Dataset::Validate` before writing it.
A generator or I/O failure can leave a partial file. Use a staging directory
when the output must appear only after the entire run succeeds.

Raw imports use growing column chunks and release each consumed field while
assembling owning outputs. Final storage still scales with sample/joint count.
Both writers buffer numeric output in fixed 16 KiB scratch. Round-to-nearest
exports use locale-independent conversion at 17 significant digits; other
rounding modes retain stream formatting. Output bytes and caller rounding modes
are preserved, including exact short fixed-point values selected from their bits.
Failed block writes stop further numeric conversion; closing reports the existing
write failure. Keep raw recordings immutable
and create separate processed artifacts. Installed JSON Schemas under
`share/robot_identification/schema` define session, candidate, review and rollback
contracts; result status remains `candidate`.

## Numerical behavior / 数值行为

- Preprocessing uses symmetric means and nonuniform three-point secant
  derivatives. Large windows use compensated rolling sums with periodic rebasing;
  short windows use direct reductions. Exceptional means and derivatives retry
  with scaled or extended-range arithmetic. Unrepresentable results fail.
- `Solve` supports WLS, ridge and Huber IRLS and reuses call-local weighted
  matrices and SVD storage. Reported rank and conditioning describe measured
  data, including with ridge. Returned weights belong to the last completed solve.
  When every Huber weight is unchanged, the next iterate reuses the current
  solution and factorization. It still counts toward the iteration limit.
- `SolveLeastSquaresAndHuber` returns both fits and the threshold used. It
  counts the least-squares fit as the first IRLS iteration. The optional
  threshold selector receives its residuals once, so a caller can estimate
  the Huber threshold without repeating the first decomposition.
- `SolveWithQrReduction` is an opt-in variant for tall, unregularized problems.
  It applies Householder reflectors to each weighted observation vector and
  computes the SVD of the square triangular factor. This avoids forming the
  tall matrix of left singular vectors. Residuals, Huber weights and degrees
  of freedom still use the original observations. Rounding may affect rank
  near a threshold or change the IRLS stopping iteration. Ridge fits,
  problems with at least as many columns as rows, and iterations where
  a reflector could overflow on extreme observations use the usual SVD.
- Covariance uses the solve's retained singular directions, including augmented
  ridge rows. Ridge solves release the augmented decomposition workspace before
  final measured-data diagnostics, keeping only the covariance directions and
  singular values. Scaled root errors preserve representable uncertainty at extreme
  scales. Rank-deficient nullspace zeros follow the minimum-norm pseudoinverse
  convention and do not imply certainty; nonfinite covariance fails.
- Residual metrics use scaled magnitudes. Single-residual RMS and mean absolute
  error equal its magnitude directly. Normalized RMSE is dimensionless;
  zero reference/zero error gives zero and zero reference/nonzero error gives
  infinity. Nonfinite predictions or residuals fail.
- Weighted excitation normalization scales the minimum and maximum original
  coefficient of each joint/parameter group to find the shared magnitude.
  Positive fixed scales preserve order; the normalized matrix and information
  score retain the original arithmetic, including directed rounding.
  Exact positive binary64 zeros need no rescaling; negative zero and all
  nonzero coefficients retain the complete scaling calculation.
- Mass-matrix validation reads exact diagonal eigenvalues before scaling, so
  a weak positive diagonal direction is retained beside a much larger entry.
  Exact zero off-diagonal entries prove their own finiteness; check the diagonal
  before using this path, and retain full finite checks for coupled matrices.
  Direct comparisons detect every nonzero coupling, including tiny entries;
  coupled matrices retain scaled symmetry and eigenvalue checks. The general
  eigensolver is created only when needed and reused within the call.
- `HarmonicTrajectory` provides owning `Evaluate` and reusable `EvaluateInto`.
  Matching output dimensions need no vector allocation; failed reusable calls
  may leave partial output. Conservative outward envelopes precede sampled
  position, velocity, acceleration and jerk limits, including both endpoints.
  Active phase overflow fails; exceptional products retry in extended range.
- `BaseParameterBasis` learns a normalized column-pivoted QR basis and checks
  dependencies on new regressors. Selected columns are identities; zero-column
  dependencies are checked directly. Generic reconstruction preserves per-row
  accumulation order with bounded scratch and an outward error result.
  `ToBaseParameters` rounds the exact stored-map dot product to nearest/ties-even
  on IEEE binary64 with gradual underflow, using a wide screen and bounded integer
  fallback. Exact overflow and nonzero results rounding to zero throw. QR learning
  itself remains numerical; keep the basis with its model and validate holdout states.
- Fourier experiment design performs deterministic coordinate search over
  coefficients with fixed offsets, frequency and parameter/noise scales. It
  improves rank, then SVD log information, under conservative limits. Exhausted
  budgets and rank deficiency remain explicit; local convergence is not global optimality.

The [algorithm notes](../docs/parameter-identification.md) specify equations,
units, rounding assumptions and limits. Numerical recovery depends on the
platform's long-double range; strict floating arithmetic is required.
[Benchmarks](../benchmarks/README.md) describe measurement and reference campaigns.

## Offline boundary / 离线边界

A numerical solve produces a candidate. Applying parameters requires independent
quality review, physical checks, holdout validation, staged hardware validation
and rollback preparation. The library does not update a running controller.
