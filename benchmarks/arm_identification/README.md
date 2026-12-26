# MuJoCo arm identification

[简体中文快速入口](../../README.md#mujoco-手臂辨识实验)

This experiment uses the left arm of EngineAI PM01 (5 joints, fixed torso, fixed elbow end retained) and the left arm of OpenArm (7 joints, fixed base, detachable gripper omitted). The extracted URDFs preserve the joint frames, axes, limits, and moving-link inertias. The arms move in free space in MuJoCo.

## Quick start

Run the commands from the RobotIdentification repository root. On Ubuntu, install the native build tools, Eigen 3.4, Python with `venv`, and `flock`.

```bash
sudo apt-get update
sudo apt-get install build-essential cmake git libeigen3-dev python3-venv util-linux
```

The launcher creates an isolated environment with Pinocchio 4.1.0 and MuJoCo 3.13.0 and builds the C++ benchmark. Fresh launcher builds were verified with Python 3.10 and 3.12. [Pinned dependencies](requirements.txt)

Use a sibling `../HumanoidAssets` directory with the two URDFs below, or pass its location with `--assets-root /path/to/HumanoidAssets`. The runner generates its own mesh-free models from these files.

| Arm | Path relative to the asset root | Select one arm |
| --- | --- | --- |
| PM01 | `Engineai_PM01/urdf/robot.urdf` | `--robot pm01` |
| OpenArm | `OpenArm/left_arm.urdf` | `--robot openarm` |

For a new asset checkout, fetch the same revision and files used by CI. [HumanoidAssets revision](https://github.com/chase6305/HumanoidAssets/tree/067393d2b63b7ffa5b022e847ef2f4436799ad70) · [Arm identification workflow](../../.github/workflows/arm-identification-ci.yml)

```bash
git clone --filter=blob:none --no-checkout \
  https://github.com/chase6305/HumanoidAssets.git ../HumanoidAssets
git -C ../HumanoidAssets sparse-checkout set --no-cone \
  /Engineai_PM01/urdf/robot.urdf /OpenArm/left_arm.urdf
git -C ../HumanoidAssets checkout --detach 067393d2b63b7ffa5b022e847ef2f4436799ad70
```

Once the URDFs are in place, run the demo.

```bash
./scripts/run_arm_identification.sh --demo --output build/arms-demo
```

The demo generates bounded Fourier references, records encoder positions and applied torques, estimates joint velocities and accelerations from positions, then fits and exports the whole-arm and payload models. It prints a summary and the path to `report.json`. Each run needs a new output directory. Omit `--output` in `--demo` mode to use an automatically named directory.

The launcher reuses its environment and native build in `build/arm-identification/`. If setup fails, check `build/arm-identification/build.log`. To use a different Python interpreter for a fresh environment, set `PYTHON` and point `ARM_IDENTIFICATION_BUILD_DIR` at a new build directory.

## Default demo results

![MuJoCo holdout motion for the PM01 and OpenArm left arms](../../docs/media/mujoco-arm-holdout.gif)

The animation renders the demo's recorded joint positions from `holdout_dense.csv` using the HumanoidAssets visual meshes. It shows each arm's 6.25 s independent holdout with a 0.35 kg box at the flange.

The torque RMSE is measured on an independent trajectory. The position RMSE is measured after reloading each whole-arm model and running 16 open-loop windows of 100 ms under recorded torques. The payload mass is fitted separately using the known arm and drive model. The simulated payload is 0.35 kg.

| Left arm | Base / full coordinates | Holdout torque RMSE [N·m] | Reloaded replay position RMSE [rad] | Fitted payload [kg] |
| --- | ---: | ---: | ---: | ---: |
| PM01 | 39 / 60 | 0.00374 | 0.000114 | 0.351104 |
| OpenArm | 55 / 84 | 0.00243 | 0.000350 | 0.350616 |

All 1,024 separately sampled workspace states per arm were within the effort limits. The identified models had positive mass matrices at all of those states and reached workspace torque RMSE of 0.01129 N·m for PM01 and 0.01549 N·m for OpenArm. Recollecting the same reference plan in MuJoCo 4.0.1 changed the whole-arm holdout RMSE by less than `1e-9 N·m` for each arm.

## Generate and reuse point plans

The default selection generates independent joint-space references for the PM01 left arm (5 joints) and the OpenArm left arm (7 joints). It does not plan coordinated left/right motion or check collisions between arms. Each arm has two 8 s training trajectories (baseline and optimized) and a separate 6.25 s holdout, with 401 points per trajectory by default. The reference CSVs contain time, joint positions, velocities, and accelerations. MuJoCo evaluates the Fourier reference on its own integration grid when tracking these points, so actual measured states are saved separately.

```bash
./scripts/run_arm_identification.sh --design-only --actuator-scale 1 --output build/arm-points
build/arm-identification/venv/bin/python benchmarks/arm_identification/check_points.py build/arm-points
./scripts/run_arm_identification.sh --demo --reference-plan build/arm-points \
  --output build/arm-planned-demo
```

In each arm directory, `baseline_states.csv`, `optimized_states.csv` and `holdout_states.csv` store joint angles in radians and their first two time derivatives. The `tau/` columns are zero placeholders until acquisition. The checker reads the arm selection and sample count from `report.json`. Add `--robot both --sample-count 401` to require both models and the default count.

Add `--jobs 2` to `--design-only` to generate both plans concurrently. The default is serial. A single model always uses one job. Point export reserves a new directory, then publishes the plans together. If generation fails, you can retry with the same output path. Simulation and fitting during acquisition remain serial.

The plan's `--actuator-scale 1` matches the demo's drive regressor. Set `--sample-count`, `--training-period-s`, and `--holdout-period-s` when generating the plan to change the point count or cycle durations. Faster cycles can cause the designer to reduce the initial motion amplitude to stay within the velocity, acceleration, and jerk bounds.

The generator writes each reference trajectory one point at a time.
`check_points.py` and `--design-only --reference-plan` validate up to 4,096
rows at a time. Acquisition retains the validated arrays for simulation.
To check an exported plan offline, copy `check_points.py`, `capture_io.py`
and `reference_plan.py` together. The checker needs only Python 3.10 or
later and NumPy. The design command uses the installed MuJoCo version
metadata and defers simulator initialization until acquisition.

When you reuse a plan, the runner verifies the asset hash, joint order, timestamps, and Fourier states. It uses the saved point count, periods, and regressor structure. You can use `--robot pm01` or `--robot openarm` on both commands to work with only one URDF.

## Refit a capture

Refit uses the saved arm models and recorded CSVs. The acquisition settings, Huber threshold, and model export choices carry over unless you override them. The refit publishes its output when the selected arms and their report are ready. If fitting fails before publication, you can retry with the same output path.

```bash
./scripts/run_arm_identification.sh --refit build/arms-demo --summary --output build/arms-demo-refit
```

Refits process one arm at a time by default. Add `--jobs 2` to a dual-arm refit to overlap native preprocessing, torque alignment and fitting. Each fit runs in its own arm directory with one OpenMP and BLAS thread. Preparing inputs and exporting MuJoCo models remain on the main thread. Two simultaneous fits can require more memory, especially with dense replay. Use `--jobs 1` for serial execution. For a single arm with `--search-torque-delay-ms`, `--jobs 2` evaluates independent delay candidates concurrently. Each worker holds its own pair of training regressions. The search compares losses in the original order after each grid completes. With two arms and automatic delay search, both jobs work on the arm with more joints first. Its fit then runs alongside the other arm's serial search and fit. The report keeps the original arm order. Older executables fall back to serial alignment within each arm.

The refit command skips loading the graphics backend by default and respects an explicit `MUJOCO_GL` setting. It preprocesses the baseline and optimized trajectories sequentially in one native process per arm. Older executables that only support the single-file `preprocess` command still work.

For a native fit with validation metrics, pass `--no-estimate-arm --no-estimate-payload`. The refit runs forward replay when the capture includes `holdout_dense.csv`. The native fit validates the entire trace. For physical arm exports, Python checks the time grid of the full trace and reloads joint values only for the windows replayed in MuJoCo.

The `arm-identification-demo` artifact from a successful CI run includes the URDFs and CSV inputs required to refit both arms. Extract it so `report.json`, `pm01/`, and `openarm/` are directly inside `build/arms-from-ci/`, then run the command below. [Arm identification workflow runs](https://github.com/chase6305/RobotIdentification/actions/workflows/arm-identification-ci.yml)

```bash
./scripts/run_arm_identification.sh --refit build/arms-from-ci --summary --output build/arms-ci-refit
```

To compare preprocessing settings on the same capture, select an estimator in the refit command.

```bash
./scripts/run_arm_identification.sh --refit build/arms-demo --raw-estimator local-cubic \
  --raw-window 17 --huber-auto --output build/arms-local-cubic
```

### Refit synchronized repeats

Pass `--repeat-capture` for each additional repetition of the same MuJoCo acquisition. The refit takes a sample-wise median of the encoder position and torque channels before preprocessing.

Each repeat must match the primary capture's selected arm models, joint order, drive, reference trajectories, recorded timestamps, acquisition mode and simulated torque delay.

The primary capture supplies the independent holdout and fit defaults. Its acquisition settings remain at the top level of the report. `training_capture_aggregation` lists every capture that contributed training samples.

To adjust the fit of an existing median, refit it directly. To add a repetition, run the median again with every original capture and the new repetition. A saved median has already reduced the original samples to a single value per channel and timestamp.

The median is calculated in fixed-size row blocks, bounding the working memory for each synchronized repetition during aggregation.

To collect repetitions with different noise seeds, reuse the first capture's point plan and disable timestamp jitter and dropout.

```bash
./scripts/run_arm_identification.sh --demo --training-period-s 5.5 --sample-count 801 \
  --raw-harmonics 14 --timestamp-jitter-ms 0 --seed 11 --output build/arms-repeat-11
for seed in 29 47 71; do
  ./scripts/run_arm_identification.sh --demo --reference-plan build/arms-repeat-11 \
    --raw-harmonics 14 --timestamp-jitter-ms 0 --seed "$seed" --output "build/arms-repeat-$seed"
done
./scripts/run_arm_identification.sh --refit build/arms-repeat-11 \
  --repeat-capture build/arms-repeat-29 --repeat-capture build/arms-repeat-47 \
  --repeat-capture build/arms-repeat-71 --output build/arms-repeat-median
```

With the default synthetic noise model and two groups of four captures, the median reduced independent payload torque error on both arms compared with the median single-capture result in each group. The comparison uses the same 5.5 s plan and applies to the repeated, synchronized simulation traces.

Refit options apply after aggregation. Use `--raw-estimator periodic-fourier-huber` for encoder spikes or `--search-torque-delay-ms 20` to estimate a common torque delay. Use `--align-torque-ms` when the signed delay is known.

## Outputs

| Path in the demo output | Contents |
| --- | --- |
| `report.json` | Source URDF hashes, joint order, dependency versions, trajectory scores, ranks, fitted parameters, and validation metrics. |
| `<arm>/{baseline,optimized,holdout}_states.csv` | Planned time, position, velocity, and acceleration, with a zero torque field. |
| `<arm>/train_{baseline,optimized}_raw.csv` | Recorded timestamps, noisy encoder positions, and applied torques with simulated sensor noise. |
| `<arm>/train_{baseline,optimized}.csv` | Training samples used by the fit, including estimated velocities and accelerations. |
| `<arm>/holdout.csv`, `<arm>/holdout_dense.csv` | Independent validation samples and the integration-rate replay trace. |
| `<arm>/holdout_predicted_physical_arm.csv` | Predicted torque from the physically constrained fit on the saved holdout states. |
| `<arm>/nominal.urdf`, `<arm>/truth.{urdf,mjb}` | Extracted unloaded model and the simulated test plant. The MJB contains the simulated drive parameters. |
| `<arm>/identified_{arm,payload}.{urdf,xml,mjb}` | Fitted arm and known-arm payload models. Use MJCF (`.xml`) to carry the fitted drive coefficients across MuJoCo versions. |

`<arm>` is `pm01` or `openarm`. In the JSON report, `robots.<arm>.fit.physical_arm_fit` contains the whole-arm metrics, `reloaded_mujoco_replay` records position error after reloading, and `robots.<arm>.fit.payload_fit` contains the separate payload estimate.

## Independent dynamics checks

Use this optional check on a completed `--demo` or `--estimate-arm` output.
It reads the exported URDFs and recorded states on CPU. No new acquisition,
MuJoCo installation, display or asset checkout is needed for the check.

```bash
python3.10 -m venv build/arm-engines
build/arm-engines/bin/python -m pip install --only-binary=:all: \
  -r benchmarks/arm_identification/requirements-dynamics.txt
build/arm-engines/bin/python benchmarks/arm_identification/check_dynamics.py \
  build/arms-demo --engine all --output build/arm-dynamics.json
```

Use a separate environment because these [optional wheels](requirements-dynamics.txt)
use a different NumPy version. For a single backend, install the listed NumPy
and just that engine's wheel. Choose `--engine drake` for Drake MultibodyPlant,
`--engine dart` for DART via `dartpy`, or `--engine pybullet` for Bullet in DIRECT
mode. `all` checks all three in one process and shares the CSV reads.
The optional output path must be new. Results are grouped by arm and engine
under `robots`. For example, `robots.pm01.drake.max_difference_nm` is the
largest absolute torque discrepancy against the native prediction.

Each engine evaluates inverse dynamics on the same holdout states. The
checker restores the fitted rotor inertia and viscous coefficients from the
tail of `physical_arm_fit.full_parameters` when present. The URDF stores the
rigid-body terms only. The exporter already folds fixed descendants into the
moving links. To avoid a default 1 kg mass, the DART and Bullet adapters
omit the empty fixed PM01 end frame from a temporary model. The source files
are unchanged.

For reports with replay, the checker uses each engine's mass matrix and
bias forces with the native semi-implicit integration rule. It checks
joint limits, effective mass and the reported position errors over the same
windows. Absolute tolerances are `1e-7` N·m for torque comparisons and
`1e-7` rad for replay metrics. This tests model transfer and numerical
agreement in free space. It does not compare contact solvers, native
time steppers or real hardware.

## Acquisition and preprocessing options

Use a forward rollout to fit from the simulated derivative states. `--acquisition inverse` selects prescribed-state inverse dynamics. For a clean torque control, set `--torque-noise-nm 0 --outlier-nm 0`.

```bash
./scripts/run_arm_identification.sh --acquisition rollout --output build/arm-rollout
```

Run the forward simulation and fit using the recorder-format position and torque measurements.

```bash
./scripts/run_arm_identification.sh --acquisition rollout --fit-input raw \
  --raw-estimator local-cubic --raw-window 9 --timestamp-jitter-ms 2 --output build/arm-raw
```

The local cubic estimator fits position against centered, scaled timestamps in each window and evaluates its first and second derivatives at the center. A nine-point window discards four points at either end and preserves each retained timestamp and torque. `--raw-estimator moving-average` selects the core's centered smoothing and finite differences. The independent holdout uses clean simulated derivatives in both cases.

`--raw-estimator periodic-fourier --raw-harmonics 7` fits the measured joint positions over one full capture period, then evaluates the derivatives analytically at the actual timestamps. It retains all position and torque samples and uses the first and last timestamps to determine the period. Use this estimator with steady periodic captures.

`--raw-estimator periodic-fourier-huber` applies Huber weighting to each joint's encoder residuals before analytic differentiation. The report records each joint's threshold in radians. To test encoder spikes, set `--encoder-outlier-rad` to the impulse amplitude. Each training position has a 1% chance of an independently signed impulse, with the realization paired across the two training trajectories.

`--timestamp-jitter-ms` shifts the capture times within the requested bound on the MuJoCo integration grid. The CSV records the actual times. The two training trajectories share the same sample offsets, and the holdout uses an independent seed.

The demo uses `--timestamp-jitter-ms auto`, which requests up to 2 ms and reduces that bound for shorter intervals. The report records the resulting bound and the actual jitter on the integration grid. An explicit numeric value keeps the requested bound fixed.

`--capture-dropout` sets the probability of losing each interior training sample, preserving the period endpoints. `--encoder-resolution-rad` rounds the raw positions to encoder increments. The training trajectories share the seeded dropout mask. These controls keep positions and torques synchronized at every retained timestamp.

## Torque-channel latency

To test alignment against a known torque latency, simulate the delay in the training channel and refit the same recorded data.

```bash
./scripts/run_arm_identification.sh --demo --torque-delay-ms 8 --output build/arms-delayed
./scripts/run_arm_identification.sh --refit build/arms-delayed --align-torque-ms 8 \
  --output build/arms-delay-aligned
```

A positive delay means that torque recorded at time `t` describes the arm at `t - d`. The Fourier estimator evaluates position and derivatives at `t - d`, keeping the original recorded time and torque value in the processed CSV. The alignment uses the periodic extension at the endpoints. The captured holdout stays synchronized and is shared across both fits.

Use `--search-torque-delay-ms 20` to search up to 20 ms in either direction. By default the search transfers each model between the two training trajectories. It accepts a shift when the mean cross-trajectory Huber loss improves by at least 2% compared with zero delay. It fits the encoder harmonics once on up to 801 points per trajectory and checks up to 17 grid shifts. For an accepted interior shift, it can evaluate one candidate between grid points and keeps that candidate if the loss decreases. The final fit uses all available samples. The per-arm `torque_alignment` report includes the tested range, loss, and applied delay. A refit inherits that delay unless an alignment option is supplied.

For a faster search on tall regression systems, add `--delay-solver qr-svd`.
The default is `svd`. Both options require `--search-torque-delay-ms` when
specified explicitly. The QR variant reduces the two weighted systems at
each candidate before computing their singular values. It applies only to
delay estimation. Final identification uses the usual solver at the chosen
delay. The report records `torque_alignment.solver` for the QR variant.
Rounding can affect close decisions and the exported parameters. Use the
default to reproduce previous runs.

```bash
./scripts/run_arm_identification.sh --refit build/arms-delayed --jobs 2 \
  --search-torque-delay-ms 20 --delay-solver qr-svd --output build/arms-delay-qr
```

### Comparing delay candidates across training trajectories

`--delay-acceptance paired` checks whether both training trajectories
support a change. It requires `--search-torque-delay-ms` and at least 32
samples per trajectory. It works with either solver and uses no holdout
data. The default `--delay-acceptance relative` retains the 2% rule.

```bash
./scripts/run_arm_identification.sh --refit build/arms-delayed --jobs 2 \
  --search-torque-delay-ms 20 --delay-solver qr-svd --delay-acceptance paired \
  --output build/arms-delay-paired
```

For a nonzero shift the paired rule requires lower loss in **both**
transfer directions. A mean reduction of at least 2% then suffices.
For reductions from 0.5% up to 2%, the mean reduction must also exceed
three estimated standard errors. A smaller reduction leaves the shift at
zero. An interpolated refinement must improve the accepted grid loss and
still pass these checks.

Each trajectory is split into 32 consecutive blocks with all joints of
each sample kept together. A block's loss is its sum of Huber losses
times 32 divided by the total number of scalar observations in that
trajectory. Subtract the candidate block losses from the corresponding
zero-delay values. If the two sets of differences have sample variances
`v1` and `v2`, the standard error estimate is
`0.5 * sqrt((v1 + v2) / 32)`. Nearby blocks can be correlated and the
search compares several candidates. Treat this as a heuristic.

The paired `torque_alignment` record includes the two loss reductions,
the estimated standard error and the thresholds. Compare
`best_trial_delay_ms` with `delay_ms` to see whether a shift was applied.
A consistent small change can pass even below 2%, while conflicting
trajectories can reject a larger change. Check synchronized captures
before using the option on new data.

### Estimating small shifts with cross-fitting

Use `--delay-acceptance crossfit` when a model fitted on one motion
predicts the other motion poorly. This option needs the same periodic
estimator, positive search bound and 32 samples per trajectory as
`paired`. Each arm still gets its own delay estimate.

```bash
./scripts/run_arm_identification.sh --refit build/arms-delayed --jobs 2 \
  --search-torque-delay-ms 20 --delay-solver qr-svd --delay-acceptance crossfit \
  --output build/arms-delay-crossfit
```

At each candidate delay, one regression uses the even-indexed samples
of both training motions and predicts the odd ones. A second regression
reverses the roles. Indices start at zero on each sampled trajectory.
All joints at a given sample stay together. The search uses at most
three solves per fold (initial fit and two Huber updates). It restores
the residuals to time order for the same 32-block comparison described
above. The final physical fit keeps its usual iteration limit.

Both trajectories must improve. A mean reduction below 2% must exceed
three estimated standard errors, even for reductions below 0.5%.
The report records `acceptance`, `folds`, `max_iterations_per_fold`,
the paired diagnostics and a zero `minimum_relative_improvement`.
Zero means there is no fixed percentage floor. A tie keeps zero delay.

The folds share the encoder fit and nearby samples may have correlated
torque errors. Check synchronized captures for false shifts and compare
holdout error before adopting this option. The delay search never reads
the holdout.

## Drive dynamics, whole-arm fit, and payload

For a new acquisition, add `--actuator-scale 1` to test synthetic reflected rotor inertia and linear viscous friction. The plant uses per-joint armature `0.04 r kg·m²` and damping `(0.02 + 0.05 r) N·m·s/rad`, where `r` is each joint's URDF effort limit divided by the largest effort limit on that arm. The scale multiplies both terms. In this mode, `truth.mjb` contains the compiled MuJoCo plant. The fit adds columns for each joint's acceleration and velocity, and the report compares against a rigid-only model fitted to the same samples. The base-parameter rank determines which combinations can be identified. See the [MuJoCo joint model reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint).

The actuator report recovers individually observable coefficients by solving for each full coordinate as a linear combination of base coordinates. All viscous coefficients are observable on both arms, and the first two rotor inertias appear as `null` individual estimates. The projected candidate uses the final Huber weighted least-squares metric to make the observable passive coefficients nonnegative within numerical tolerance. Its holdout and mass-matrix metrics are reported alongside the unconstrained fit.

The following command collects raw encoder measurements and runs forward replay with drive dynamics.

```bash
./scripts/run_arm_identification.sh --acquisition rollout --actuator-scale 1 --replay \
  --fit-input raw --raw-estimator periodic-fourier --timestamp-jitter-ms 2 \
  --output build/arm-drive-replay
```

Add `--estimate-payload` when the arm and drive dynamics are known. The solver subtracts that prior model's torque and identifies the 10 inertial coefficients of the terminal payload. It preserves the fitted mass and center of mass while projecting the centered second-moment matrix onto positive eigenvalues when needed. The resulting `identified_payload.urdf` and `identified_payload.mjb` can be loaded again, and the runner checks the binary model's holdout torque against the native regression prediction.

By default the box sits with one face on the URDF mounting plane. For PM01 the mounting frame is `J_FIXED_ELBOW_END_L`, and the box extends along local −Z. For OpenArm it is `LEFT_HAND_CONNECTOR`, and the box extends along local +Z. The center is half the box depth beyond the mounting plane. The default centers in the last moving link's frame are `[0.03, -0.02, -0.16]` m for PM01 and `[0, 0, 0.1201]` m for OpenArm.

Use `--payload-kg` and `--payload-size-m X Y Z` to change the box. To place its center explicitly in the last moving link's frame, use `--payload-center-m X Y Z`. For a mounted box, the report records each arm's resolved `payload_center_xyz_m` and, for the default mount, `payload_flange_joint`. Refitting a capture uses the saved truth URDF and recorded data.

Add `--estimate-arm` to fit the moving links and drive coefficients together. The solver takes the optimized trajectory and final Huber weights, then fits link pseudo-inertia matrices constrained to be at least 2% of their nominal matrices. Rotor inertia and viscous damping are nonnegative. The prior weight in normalized coordinates is the squared robust torque residual scale divided by the observation count, limited to `[1e-11, 1e-6]`. The nominal URDF helps select a full parameter vector among dynamically equivalent models. Each reported moving-link inertia includes any welded descendants, and the terminal payload can be absorbed into the last moving link. See [Wensing, Kim and Slotine on physically consistent inertial identification](https://arxiv.org/abs/1701.04395).

`identified_arm.urdf` preserves the joint kinematics and contains the estimated link inertias. `identified_arm.mjb` and `identified_arm.xml` also contain the estimated drive coefficients when they are fitted. The portable MJCF text and version-specific MuJoCo binary agree to `1e-10 N·m` on every holdout torque. The payload export provides the same three formats. See [MuJoCo model encoding](https://mujoco.readthedocs.io/en/3.13.0/programming/modeledit.html#model-encoding-saving).

The runner compares the reloaded binary's predicted holdout torque against `holdout_predicted_physical_arm.csv` to within `1e-7 N·m` and, with `--replay`, steps it under the recorded holdout torques. `physical_arm_fit` in the report contains the full coordinates, solver convergence, holdout errors, and replay results. The demo summary shows this model's metrics.

If the first torque check exceeds the tolerance, the exporter diagonalizes
the same full link inertias with NumPy and retries the MuJoCo export with
explicit principal moments and axes. The URDF keeps the original tensors.
In that case `urdf_import_max_difference_nm` records the initial discrepancy.
The final MJCF and MJB must pass the same torque and replay checks. Loading
the URDF directly in MuJoCo may reproduce the original rounding error.

Use `--principal-inertias` with a whole-arm fit to start with explicit
principal moments and axes. This can reduce rounding errors in states
outside the holdout even when the default export passes the torque check.
The option affects the identified arm's MJCF and MJB. It leaves the URDF,
native predictions, and payload export unchanged. A refit inherits the
setting from `report.json`. Use `--no-principal-inertias` to return to the
default import and retry behavior.

```bash
./scripts/run_arm_identification.sh --refit build/arms-demo --jobs 2 \
  --principal-inertias --output build/arms-principal
```

The reloaded arm also predicts torque on 1,024 independent workspace states within the middle 85% of each padded joint interval, with speeds up to 75% of the design caps and accelerations up to 18 rad/s². `workspace_validation` reports the count within the simulated effort limits, the smallest fitted mass-matrix eigenvalue, and the nominal and identified torque errors. These samples are generated independently of the fitted trajectories.

## Offline gravity compensation

Use the demo's exported MJCF to compute the static joint torques needed
to hold each pose from `holdout.csv` in free space.

```bash
build/arm-identification/venv/bin/python benchmarks/arm_identification/gravity_compensation.py \
  build/arms-demo --robot pm01 --output build/pm01-gravity.csv
```

Choose `pm01` or `openarm`. The default `--model identified_arm` requires
a whole-arm fit. Use `--model identified_payload` for a payload fit on the
nominal arm. Both describe the loaded arm, so use one model at a time.
The output path must be new. Each row contains the source timestamp and
`tau_gravity_nm/<joint>` values in the arm's joint order.

The calculation uses the exported base orientation and gravity vector.
At zero velocity the MuJoCo bias equals the holding torque g(q).
Recorded velocities, accelerations and torques do not enter this calculation.
The CSV is for offline analysis. It omits tracking feedback, motion-dependent
terms and contact forces. It does not connect to hardware.

### Compare pose holding and switch the load

```bash
py=build/arm-identification/venv/bin/python
arm=benchmarks/arm_identification
"$py" "$arm/compare_gravity.py" build/arms-demo --robot openarm \
  --pose 0 --seconds 2 --output build/openarm-hold
"$py" "$arm/compare_gravity.py" build/arms-demo --robot openarm \
  --attach-at 0.5 --detach-at 1.5 --output build/openarm-switch
```

Use the original simulated capture with `truth.mjb`, a nonzero payload,
and at least one fitted model. The zero-based holdout pose starts at rest.
Every run uses the same applied torque limits and PD feedback
`30 (q_target − q) − 1.8 v` in N·m for angles in radians and speeds in rad/s.
The controller adds either zero, unloaded nominal gravity or fitted gravity
evaluated at the current pose. Applied torques are clipped to the recorded
effort limits. Constraint activation or a simulator warning aborts publication.

With no events the load is present throughout. An attachment starts the
run unloaded. A detachment alone starts it loaded. When both events are
specified, attachment must precede detachment. Events snap to distinct
interior integration steps. The plant switches between the unloaded and
loaded models, keeping positions, velocities and drive coefficients.
Fitted controllers switch between nominal and fitted gravity at the same
step by default. This represents a known, instantaneous handoff without a
contact impulse or a payload estimator.

To model a late load signal, append `--switch-delay 0.05` to the second
command. This delays the fitted controllers by 50 ms after each event.
The initial model, plant transitions, displayed payload and baseline
controllers stay unchanged. The nonnegative delay rounds to the nearest
integration step. A nonzero request requires a payload event and records
`switch_delay_steps` in the report. Each delayed switch must occur before
the final step. This parameter models a constant delay, independent of ROS
transport.

Each controller produces time, q, applied torque and height in a CSV.
Height always refers to the same point on the final link, the payload
center even when the object is absent. `comparison.json` records the
switch steps, downward excursion, maximum absolute height deviation,
signed final drop, joint errors and saturation count. A negative final
drop means the point rose.

### Sweep holdout poses and load signal delays

Use `sweep_gravity.py` when only peak errors and aggregate statistics are
needed. For example, run 80 poses at four compensation delays (0, 10, 20
and 30 integration steps) with the same payload cycle as above.

```bash
"$py" "$arm/sweep_gravity.py" build/arms-demo --robot openarm \
  --start 0 --stop 400 --stride 5 --attach-at 0.5 --detach-at 1.5 \
  --max-delay-steps 30 --delay-stride 10 --output build/openarm-sweep
```

The holdout range excludes `--stop` and defaults to all rows. The default
maximum delay is zero. A positive maximum requires a load event. The delay
grid starts at zero and includes each multiple of the stride up to the
maximum. The last event plus the maximum must precede the final step.
For each pose, the feedback and nominal baselines run only once, at zero
delay. Each fitted model runs once per pose and delay. Work grows with
the product of pose count, delay count and simulation duration.

- `report.json` records the selected ranges, event steps and time base.
- `trials.csv` contains the single-run metrics for every tested case.
- `summary.csv` gives the median, 95th percentile and worst peak absolute
  height deviation in mm for each controller and delay. It also records the
  first worst holdout index and the total number of clipped integration
  steps. Use `compare_gravity.py` with that pose and the row's `delay_s`
  as `--switch-delay` to inspect the full trace.

The sweep loads the models once, resets each simulation and writes results
incrementally in a temporary directory. A failed simulation aborts the
sweep and reports the pose, controller and delay.

### Track a moving reference with C++ feedforward

Start with the original `--demo` rollout. Build the optional adapter against
the repository's Pinocchio package (0.3.0 or newer). The adapter reads the
URDF and checks the scalar joint names and their order before evaluating
the reference terms. It runs as an offline batch process.

```bash
py=build/arm-identification/venv/bin/python
arm=benchmarks/arm_identification
cmake --build build/arm-identification/benchmark --target arm_feedforward --parallel 1
"$py" "$arm/compare_tracking.py" build/arms-demo --robot openarm \
  --attach-at 1.5 --detach-at 4.5 --output build/openarm-track
"$py" "$arm/compare_tracking.py" build/arms-demo --robot openarm \
  --attach-at 1.5 --detach-at 4.5 --switch-delay .05 --output build/openarm-lag
```

Use `--executable PATH` for a custom adapter build. Select `pm01` or
`openarm` and a fresh output directory. The dense holdout supplies the
reference position, velocity and acceleration on the plant time grid.
The experiment ignores recorded torques. It starts at the first reference
position and velocity, and runs the same PD feedback with gains 30 and 1.8
on each joint, clipping the total effort to the capture's per-joint limits.

| Output | Terms added to feedback at the reference state |
| --- | --- |
| `feedback.csv` | None |
| `gravity.csv` | Gravity |
| `gravity_friction.csv` | Gravity and viscous friction |
| `full.csv` | Rigid-body inverse dynamics, drive inertia and viscous friction |

The plant switches between the empty arm with its simulated drive and
`truth.mjb`. The default controller switches between `nominal.urdf` and
`identified_arm.urdf`, keeping the same fitted drive coefficients throughout.

Both tracking commands accept `--model identified_payload` for captures
with an exported payload fit. This variant uses the known arm and drive
priors supplied to the payload solver, plus `identified_payload.urdf`
while loaded. It can run without a whole-arm fit. The two fits assume
different prior knowledge. The output JSON records the selected model.
For example, compare the following run to `build/openarm-track`.

```bash
"$py" "$arm/compare_tracking.py" build/arms-demo --robot openarm \
  --model identified_payload --attach-at 1.5 --detach-at 4.5 \
  --output build/openarm-track-payload
```


Omitting both events keeps the arm loaded. A lone attachment starts empty
and a lone detachment starts loaded. Positions and velocities are continuous
across switches. The simulation omits impacts, grasp forces and load detection.
Only the controller's model change is delayed. Times in seconds round to
integration steps, with the exact indices recorded in `comparison.json`.

The trace records pre-step position, limited command and the Euclidean
distance in mm between the simulated and reference positions of the same
point fixed to the tool at the payload center, including while unloaded.
The report gives joint and point errors, peak applied effort and the number
of saturated integration steps. The last command is diagnostic only.
Joint RMSE averages squared errors across samples and joints before taking
the square root. Point RMSE uses one 3D distance per sample. These are
tracking errors on a known simulated trajectory. They do not measure
hardware accuracy or control-loop latency.

To vary when the load is picked up, run a small sweep with full feedforward.

```bash
"$py" "$arm/sweep_tracking.py" build/arms-demo --robot openarm \
  --first-attach-step 1024 --last-attach-step 1536 --attach-stride 256 \
  --duration-steps 1024 --max-delay-steps 51 --delay-stride 17 \
  --output build/openarm-track-grid
```

Both ranges include their upper bound when reached by the stride. The
duration is the number of steps carrying the load. The last delayed switch
must precede the final sample. Each row of `trials.csv` covers a full
trajectory. It also reports the peak point error from attachment up to
but excluding release, and from release through the last sample. The
runner reuses the trajectory before each attachment across all delays.
It writes the time grid and trial count to `report.json`. Multiply any
event index by `timestep_s` to reproduce that row with `compare_tracking.py`.

For a flexible pick time, `timing.csv` selects an attachment step for
each tested delay bound. For each start, take the largest peak point
error across **all sampled delays up to that bound**. Exclude the start
if any of those trials saturated. Pick the smallest remaining worst error.
Ties favor earlier starts and earlier worst delays. Blank fields mean
that no start qualified. To replay the worst trial at the chosen start,
use `worst_delay_steps`, which may be smaller than `max_delay_steps`.

These choices describe the sampled trajectory and a constant model
switch delay shared by both events. They assume the task can move the
pickup and release together. They do not certify untested intermediate
times, variable delays, grasp feasibility or hardware performance.

### Optimize the pickup time with independent delays

If the two load signals can arrive with different delays, optimize against
the Cartesian product of the pickup and release delay grids. This example
uses full feedforward and a one-second carry on the demo integration grid.
For a short check, start with a small number of pickup times and delays.

```bash
py=build/arm-identification/venv/bin/python
arm=benchmarks/arm_identification
"$py" "$arm/optimize_tracking.py" build/arms-demo --robot pm01 \
  --first-attach-step 256 --last-attach-step 4864 --attach-stride 256 \
  --duration-steps 1024 --max-attach-delay-steps 10 \
  --max-detach-delay-steps 10 --output build/pm01-independent
```

Use the same `arm_feedforward` executable and `--model` options as
`compare_tracking.py`. All grid arguments are integer integration steps.
The default pickup and delay strides are 1. The last pickup is included
if reached by its stride. Each delay axis starts at zero, advances by
`--delay-stride` and always includes its specified upper bound. The
maximum pickup delay must be shorter than the carry interval so even an
immediate release update comes after the pickup update. The last possible
controller change must precede the final sample.

- `report.json` includes the grid, evaluated pair count and `choice`.
  The selected pickup minimizes the maximum point error across all delay
  pairs without effort saturation. Ties favor earlier pickups, then the
  lexicographically first worst delay pair. If every pickup saturates for
  at least one pair, `choice` is null.
- `tested.csv` contains every simulated combination, in evaluation order.
  `candidates.csv` reports the largest error observed per pickup and
  whether it was fully tested, saturated or pruned. A pruned peak is only
  a lower bound. Do not use it as the candidate's true worst error.
- The search first tests both maximum delays. It prioritizes small
  observed maxima, trying mixed extremes before scanning the remaining
  pairs. As soon as a candidate cannot beat a fully evaluated solution,
  the search can skip its remaining pairs. This gives the same choice
  as exhaustive search on the specified grid without assuming that error
  increases with delay. Untested pairs are not checked for simulation
  warnings or contact. A warning on any tested pair aborts the search.
  The runner reuses empty motion before pickup and the loaded state before
  release across compatible trials.

Add `--peak-limit-mm 1` to find **all** pickup times whose peak stays
at or below 1 mm without saturation across the specified delay pairs.
The normal minimax choice is still reported, even if it exceeds the limit.
The extra `acceptable_ranges` field in `report.json` contains inclusive
[first, last] step pairs, with spacing given by `attach_stride`. An empty
list means no pickup met the limit. Use unit stride to check every step
between the endpoints. For example, with an acceptable range [100, 108]
at unit stride, a nominal pickup at 104 can shift by up to four steps
in either direction if release shifts by the same amount. This is a
simulation result for the specified motion and loads. The search fully
tests every passing pickup, which can increase runtime for loose limits.

Check one or more saved searches with Python 3.10+ and its standard library.

```bash
python3 "$arm/verify_tracking.py" build/pm01-independent
```

The verifier checks grid membership, duplicate trials, per-candidate
summaries, saturation evidence and tie breaking. It requires the lowest
observed bound among unsaturated candidates to belong to a fully tested
pickup. This checks the selection given the recorded measurements. To
validate the measurements themselves, rerun the simulation.

To account for an early or late **physical pickup**, run the verifier
with `--pickup-jitter-steps J`. Use a threshold search with unit pickup
stride. The following example allows the entire one-second carry to shift
by up to two integration steps either way. The signal delays still start
at the actual pickup and release times.

```bash
"$py" "$arm/optimize_tracking.py" build/arms-demo --robot pm01 \
  --first-attach-step 4540 --last-attach-step 4560 --duration-steps 1024 \
  --max-attach-delay-steps 11 --max-detach-delay-steps 11 \
  --peak-limit-mm 1 --output build/pm01-window
python3 "$arm/verify_tracking.py" --pickup-jitter-steps 2 build/pm01-window
```

You can supply multiple search directories for different fitted models
of the same robot. Use the same reference, grids, duration, time step
and error limit. The verifier intersects their passing steps, then
requires every actual pickup in the inclusive interval from nominal
minus J to nominal plus J to pass. It returns nominal ranges and the
earliest nominal pickup minimizing the worst peak across all models,
pickup shifts and tested delay pairs. The choice is null if no full
window passes. Set J to zero to compare fits without physical jitter.

Replay any tested pair with `compare_tracking.py`. Multiply the event and
delay steps by `timestep_s` in the report. For example, these arguments
select event steps 4608 and 5632 with delays 10 and 0 on the demo grid.

```bash
"$py" "$arm/compare_tracking.py" build/arms-demo --robot pm01 \
  --attach-at 4.5 --detach-at 5.5 --switch-delay 0.009765625 \
  --detach-delay 0 --output build/pm01-independent-replay
```

The optional `--detach-delay` overrides `--switch-delay` for release only
and requires both physical events. The report records the override as
`detach_delay_steps`. Without the override, both changes still share one delay.

### Render and export with Blender

Use a full HumanoidAssets checkout including the visual GLBs for the same
URDF revision. The sparse checkout for dynamics alone omits these meshes.
The renderer verifies each source URDF hash and keeps the authored materials.
Run Blender separately from the benchmark environment. The examples use
Cycles on the CPU with two threads. Blender 5.3.1 was used for validation.

```bash
blender -b --factory-startup -t 2 --python-exit-code 1 \
  --python benchmarks/arm_identification/render_arm.py -- build/arms-demo \
  --width 1920 --fps 24 --samples 32 --output build/frames
ffmpeg -n -framerate 24 -start_number 1 -i build/frames/frame_%04d.png \
  -c:v libx264 -threads 2 -crf 17 -pix_fmt yuv420p -movflags +faststart build/arms.mp4
```

The renderer uses the two independent left-arm models on display stands.
The stand offsets are visual only. Joint angles are linearly interpolated
from `holdout_dense.csv` at frame time (index − 1) / fps. The final
periodic endpoint is excluded. Pass `--robot pm01` or `--robot openarm` to
select a single arm. Use `--first 1 --last 1 --width 640 --samples 4`
for a preview. PNG output skips existing frames, so choose a fresh folder
if any inputs or settings change.

For a fresh PNG export, `--reuse-stills` copies consecutive frames only
when all interpolated joint angles and load visibility are unchanged.
The first requested frame is always rendered, even in a partial range.
This option assumes a static studio, deterministic sampling and assets
without independent animation. Reused files retain the source PNG metadata.
Use the default mode for resuming existing folders or exporting USD.

Use `--comparison build/openarm-track` for a moving comparison of feedback
only, gravity and full feedforward, from left to right.
For a static comparison, the order is feedback only, nominal gravity,
then the fitted payload model (whole-arm fit if no payload fit exists).
Use `--trace build/openarm-hold/feedback.csv` in place of `--comparison` to
render just one trajectory.

```bash
blender -b --factory-startup -t 2 --python-exit-code 1 \
  --python benchmarks/arm_identification/render_arm.py -- build/arms-demo \
  --robot openarm --comparison build/openarm-switch --output build/hold-frames
```

Use `--columns LEFT CENTER RIGHT` instead of `--comparison` to select
three synchronized CSVs from separate comparison runs. Each file must
belong to a result in its directory's `comparison.json`. The renderer
checks the robot, holdout pose or moving reference digest, starting positions,
time grid and payload event steps. Use the same source capture for all columns. The controller
and compensation delay may differ. The displayed load follows the plant
events, including during the delay.

```bash
for ms in 0 50 100; do
  "$py" "$arm/compare_gravity.py" build/arms-demo --robot openarm \
    --attach-at 0.5 --detach-at 1.5 --switch-delay "${ms}e-3" \
    --output "build/switch-$ms"
done
blender -b --factory-startup -t 2 --python-exit-code 1 \
  --python "$arm/render_arm.py" -- build/arms-demo --robot openarm \
  --columns build/switch-0/identified_payload.csv \
    build/switch-50/identified_payload.csv build/switch-100/identified_payload.csv \
  --reuse-stills --output build/delay-frames
```

To compare **pickup times** on the same moving reference, add
`--vary-load-times` to `--columns`. Each run must have an interior pickup
and release, with the same carry duration in integration steps. The
three columns keep separate load visibility schedules in PNG and USD.
The default still requires identical events. The following runs use the
same feedback, full feedforward, and controller delays.

```bash
for at in 0.5 1.5 4.5; do
  "$py" "$arm/compare_tracking.py" build/arms-demo --robot pm01 \
    --attach-at "$at" --detach-at "$("$py" -c "print($at+1)")" \
    --switch-delay 0.05 --output "build/pick-$at"
done
blender -b --factory-startup -t 2 --python-exit-code 1 \
  --python benchmarks/arm_identification/render_arm.py -- build/arms-demo \
  --robot pm01 --columns build/pick-0.5/full.csv build/pick-1.5/full.csv \
  build/pick-4.5/full.csv --vary-load-times --output build/pick-frames
```

### Isaac Sim kinematic replay

Use `--usd` to create an animated OpenUSD scene in a new directory.
Keep its textures beside `arms.usdc`. The same trace, comparison and
frame options apply. The default scene has a fixed camera, studio lights
and both arms. The display models use meters and Z up.

```bash
blender -b --factory-startup -t 2 --python-exit-code 1 \
  --python benchmarks/arm_identification/render_arm.py -- build/arms-demo \
  --usd --output build/arm-twin
"$ISAAC_SIM_ROOT/python.sh" benchmarks/arm_identification/isaac_replay.py \
  build/arm-twin/arms.usdc --headless --positions build/arm-links.csv
```

Set `ISAAC_SIM_ROOT` to a local standalone installation. Use a clean shell
without ROS or cmeel library overrides. The headless path loads USD and the timeline
without the viewport or RTX shader compilation. It verifies the timeline at
each authored frame. The optional CSV records USD link origins relative to
each display base in meters, ordered by time and then base name.
Omit `--headless` for looping playback in the GUI.
The stage replays measured joint motion. It contains no independent PhysX
controller, collision response or live hardware binding.

### Check the dynamics independently in Isaac Sim

The optional PhysX check uses the standalone Isaac Sim 6.0.1 Python runtime
and a CPU physics scene. It does not use Blender or the display offsets.

```bash
"$ISAAC_SIM_ROOT/python.sh" benchmarks/arm_identification/isaac_dynamics.py \
  build/arms-demo --output build/arm-physx
```

The checker accepts the contact-free serial hinge chains exported by this
benchmark. It rebuilds a welded-base USD articulation in memory from each
`identified_arm.xml`, including the centers of mass, principal moments,
inertia orientations and transformed joint axes. The fixed base is assigned
a positive inertia for PhysX. It contributes no torque to the moving joints.

At each holdout state, PhysX supplies the mass matrix, velocity-dependent
forces and static holding torques. The checker adds fitted rotor inertia
times acceleration and viscous damping times velocity, once. It compares
the sum against the native predicted torques after matching timestamps,
joint order and states. This is an inverse dynamics check without contacts
or time integration of the measured trajectory. The PhysX tensor interface
uses float32, so this check has its own absolute tolerance of 1e−4 N·m.

The new output directory contains one CSV of holding torques per arm and a
JSON report with the largest absolute discrepancy, joint and time. A failed
check does not publish the directory. Run the separate Blender and Isaac Sim
commands above to inspect the recorded motion visually.

## Use an existing native build

An existing core and Pinocchio installation can also build the benchmark with `cmake -S benchmarks/arm_identification -B build/arm-bench` and `cmake --build build/arm-bench --parallel 2`. In that case, run `run_experiment.py` with `--executable build/arm-bench/arm_identification` and a Python environment containing MuJoCo and NumPy. See the [standalone installation guide](../../README_EN.md#standalone-build).

## Protocol

Before column normalization, the benchmark zeros calibration columns below 64 machine epsilons times the largest calibration entry. It checks the same columns against this bound in subsequent regressors. This removes two numerical directions in the PM01 root inertia and keeps the reported rank stable across simulator versions.

1. The Pinocchio rigid-body regressor builds the base-parameter basis from 192 deterministic calibration states. These states are used only to learn linear dependencies in the regressor. The existing Fourier optimizer improves the mean log information score in that fixed basis under position, velocity, acceleration, and jerk limits. The position interval has a 5% margin at each end and the speed cap is the smaller of 80% of the URDF limit and 4 rad/s. The acceleration and jerk caps are 25 rad/s² and 160 rad/s³.
2. The benchmark automatically generates 401 joint references for each 8 s training trajectory and an independent 401-point holdout over 6.25 s. The Fourier coefficients let the rollout evaluate the same continuous reference at every integration step. With `--acquisition rollout`, a computed-torque controller based on the unloaded model tracks the reference while the loaded MuJoCo plant integrates with steps of at most 1 ms. It tracks the periodic reference for 3 s before recording, limits applied torque to each joint's URDF effort, and records position, velocity, acceleration, and applied torque at the same instant. The acceleration feedback gains are 10,000 s⁻² for position error and 200 s⁻¹ for velocity error. The plant and replay both use semi-implicit Euler with the viscous force evaluated explicitly. With `--acquisition inverse`, MuJoCo evaluates the torque at each analytical reference state and rejects torques above the URDF effort. Both modes reject active constraints and use gravity `(0, 0, -9.81) m/s²`. See the [MuJoCo stepping and inverse-dynamics documentation](https://mujoco.readthedocs.io/en/stable/programming/simulation.html).
3. The truth model includes a fixed 0.35 kg box mounted at the flange. For the default noisy experiment, each training torque gets Gaussian noise with 0.02 N·m standard deviation and a 1% chance of an additional signed 0.75 N·m impulse. The baseline and optimized trajectories share the same noise realization by sample index and joint. Holdout labels remain clean. OLS and Huber (threshold 0.06 N·m) fit the loaded-arm inertial combinations using the nominal arm's kinematics. The known payload is used to construct the simulator and the oracle check, and never enters the fitted regression problem.
4. The fit solves `tau = Y_base(q, dq, ddq) beta`, where `beta = full_to_base * theta` and `theta` stacks the Pinocchio rigid-body coordinates. The oracle limits the maximum MuJoCo versus full Pinocchio torque error to `1e-7 N·m`, allowing for the URDF importer's conversion of full inertia tensors to principal axes. It independently limits the change introduced by reducing the Pinocchio regressor to `1e-8 N·m`. The reported coordinates describe observable combinations that include the payload. Individual masses, centers of mass, and inertia tensors cannot be recovered uniquely from these data.

`report.json` records source URDF hashes, tool versions, joint order, design scores, ranks, condition numbers, effort fractions, and holdout errors in N·m. It also includes the zero-based selected regressor columns, normalization scales, full-to-base mapping, and fitted and oracle base coordinates. Full coordinates repeat the Pinocchio order `mass, mcx, mcy, mcz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz` for each joint, with inertia about the corresponding joint-frame origin. The per-arm directories contain temporary models and CSVs matching the core contracts. The `*_states.csv` files contain the automatic references with placeholder zero torque. The `*_raw.csv` files contain timestamps, joint positions, and torque. The processed `train_baseline.csv`, `train_optimized.csv`, and `holdout.csv` files also contain velocity and acceleration. Raw training positions include paired encoder noise with a default standard deviation of `5e-5 rad`.

`--huber-auto` sets each training trajectory's threshold to `1.345 × 1.4826 × MAD` of its OLS torque residuals, with a numerical floor for clean inputs. The fitted thresholds appear in the report.

The forward check reconstructs the joint-space mass matrix from the acceleration-linear part of the regressor and checks its symmetry and smallest eigenvalue at up to 81 calibration poses and 81 holdout poses. It predicts acceleration by solving `M(q) ddq = tau - bias(q, dq)` at the holdout poses. The acceleration RMSE is `null` when any tested holdout mass matrix fails validation. `holdout_predicted_optimized_huber.csv` contains the optimized Huber torque predictions on the exact states recorded in `holdout.csv`.

With `--replay`, `holdout_dense.csv` records the states and torques at every integration step. The nominal and fitted models each start at the recorded state of 16 independent 100 ms windows and integrate under the same applied torques. The report counts completed windows and gives position errors when all windows complete.

The simulator evaluates long references in blocks and interpolates delayed torque from adjacent integration ticks. For a 160 s OpenArm capture with 401 recorded points and an 8.3 ms delay, the collection process used about 64 MiB peak RSS, down from about 110 MiB when it held the full reference and torque history. The recorded arrays matched exactly in that comparison.

Saving the pre-step state directly into the recorder's arrays made dense eight-second captures about 13% faster across both arms in five paired runs. Recorded samples, dense traces, and capture diagnostics matched exactly.

For paired preprocessing comparisons on an existing `--fit-input simulator` run, replay the same raw samples through each window.

```bash
benchmark_dir=build/arm-identification
"$benchmark_dir/venv/bin/python" benchmarks/arm_identification/compare_raw.py \
  --executable "$benchmark_dir/benchmark/arm_identification" \
  --output build/arm-window-comparison.csv build/arm-rollout
```

## Reference results

Prescribed-state inverse dynamics holdout torque RMSE in N·m, with fitted results reported as medians over the CI noise seeds `20261124, 11, 29, 47, 71`.

| Left arm | Base / full coordinates | Unloaded nominal | Baseline OLS | Baseline Huber | Optimized OLS | Optimized Huber |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PM01 | 31 / 50 | 0.52037 | 0.04355 | 0.01103 | 0.01234 | 0.00431 |
| OpenArm | 43 / 70 | 0.43266 | 0.03789 | 0.01160 | 0.01109 | 0.00337 |

In the clean control, the relative error against the known base coordinates is about `1.38e-9` for PM01 and `6.42e-9` for OpenArm. These figures characterize rigid-body inverse dynamics along prescribed trajectories in simulation.

At torque noise `0.20 N·m` and encoder noise `0.0008 rad`, the OpenArm median holdout torque RMSE over six seeds was `0.05153 N·m` for optimized Huber and `0.02148 N·m` for the constrained model. The reloaded constrained model finished all 16 replay windows on each seed.
