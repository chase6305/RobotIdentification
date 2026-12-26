# robot_identification_pinocchio

Optional fixed-base rigid-body regressor for `robot_identification`. It wraps
Pinocchio's joint-torque regressor without adding Pinocchio to the lightweight
core package.

参数顺序严格跟随 Pinocchio `Inertia::toDynamicParameters()`：每个非 universe
joint 依次为 `mass, mcx, mcy, mcz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz`。参数名称包含
模型关节名，因此结果可以审计，不能仅凭数组位置写回模型。

The positional backend accepts fixed-base models with `nq == nv`; sample vectors
follow model q/v order. Named batch assembly additionally requires one coordinate
per joint and matching dataset names. Floating-base identification requires a
separately versioned dataset contract rather than dropping base coordinates.

```bash
colcon build --packages-up-to robot_identification_pinocchio
colcon test --packages-select robot_identification_pinocchio
```

Use `JointActuatorRegressor` around this backend when drive inertia, viscous or
Coulomb friction, and torque bias should be estimated together with rigid-body
parameters. Full rank and physical validation remain mandatory.

For a complete dataset, use the 0.2.0 batch API:

```cpp
robot_identification_pinocchio::PinocchioRegressor backend(model);
auto problem = backend.BuildProblem(dataset);
```

`BuildProblem` reuses one call-local `pinocchio::Data` across samples. The
0.2.1 implementation copies its current regressor directly into the final owning
problem. Core 0.1.1 supplies the shared internal assembly helper; that detail
header is not a stable extension interface.

The core assembler retains dataset validation, row ordering and weights. Independent
calls may run concurrently on the same backend, provided the shared model is not
modified. `Compute(sample)` remains available for individual samples and generic
backend composition. It retains one workspace for the most recently used model
per thread, keyed by model address and shared ownership; mutable scratch is not
shared across threads. Returned matrices own storage. Published model structure
must stay unchanged. The batch
API is additive, with no object layout or vtable change. Consumers calling it
must require and link the 0.2.0 package.

整批数据建议使用 0.2.0 新增的 `backend.BuildProblem(dataset)`。每次调用独占一个
Pinocchio 工作区并在样本间复用；数据校验、行顺序和权重仍由核心组装器处理。
在共享模型不被修改的前提下，同一后端允许并发批量调用。单样本 `Compute`
按线程复用最近模型的独立工作区，以地址和共享所有权识别模型；返回矩阵拥有
存储，已发布模型的结构须保持不变。适用于通用后端组合，不改变对象布局或虚函数表；
调用新接口的消费者需要链接 0.2.0。

0.2.1 将当前回归块直接写入最终拥有存储的问题矩阵，省去逐样本临时矩阵；构建
需要核心 >=0.1.1，以共享同一组装校验。安装的 `detail` 头文件属于内部实现，
不作为稳定的第三方扩展接口。

The named batch API requires one q/v coordinate per model joint and dataset names
in the model's q/v order. Wrong names, permutations, and ambiguous multi-DoF joint
labels fail before workspace construction. Configure the recorder's `joint_names`
accordingly. Positional `Compute(sample)` supports the existing fixed-base
`nq == nv` interface; generic assembly callers remain responsible for coordinate
ordering.

具名批量入口要求每个模型关节只有一个 q/v 坐标，数据集名称顺序必须与模型一致。
名称错误、顺序颠倒和多自由度关节的歧义标签会提前报错；采集时应相应配置
`joint_names`。位置式 `Compute(sample)` 保留原有固定基座 `nq == nv` 接口，通用
组装调用方需要自行保证坐标顺序。


With core >=0.2.0, `BaseParameterBasis` can analyze a rich batch regressor and
`BaseParameterRegressor` can wrap this backend for identifiable coordinates.
Pass the wrapped backend to `OptimizeExcitationDesign` for constrained Fourier
experiment design. The optional `pinocchio_design_test` validates this pipeline
against native RNEA torque on training and independent trajectories. The existing
backend API retains its core >=0.1.1 requirement.

核心 >=0.2.0 时可将丰富批次的回归矩阵用于基参数分析，再包装本后端做受限
Fourier 激励优化。基参数组合需与原始惯性值区分；原生 RNEA 集成测试包含独立
轨迹验证，既有后端接口的最低核心版本仍为 0.1.1。

## Gravity, friction and inverse dynamics

Version 0.3.0 adds `<robot_identification_pinocchio/feedforward.h>`.
Existing regressors require no migration. Rebuild consumers to use the new
symbols. Construct one workspace for each loop and load configuration, then
select the appropriate prebuilt workspace at a sample boundary.

```cpp
using robot_identification_pinocchio::Feedforward;
using robot_identification_pinocchio::DriveTerms;

// Outside the loop, with model and coefficients in the same joint order.
DriveTerms drive;
drive.drive_inertia = rotor;
drive.viscous = damping;
drive.coulomb = dry_friction;
drive.coulomb_velocity_deadband = 0.01;
Feedforward loaded(model, drive);
Eigen::VectorXd effort(model.nv);

// At each update use the method appropriate to the application.
bool valid = loaded.Gravity(q, effort);
// For full feedforward, use loaded.Compute(q, v, a, effort) instead.
```

The constructor copies the fixed-base model, which must have one scalar
coordinate per joint. It allocates a private Pinocchio workspace and checks
the coefficient sizes, finiteness and signs. Empty vectors mean zero.
Only the constant bias may have a negative coefficient. Nonempty vectors
must have `model.nv` entries. The Coulomb deadband must be finite and
nonnegative. Invalid configuration throws `std::invalid_argument`.

- `Gravity` computes the effort required to hold q against model gravity.
  Set gravity in the base frame before construction. The demo uses
  (0, 0, −9.81) m/s².
- `Friction` returns Bv + C sign(v), elementwise. The sign term is zero
  whenever |v| is at or below the deadband, matching `JointActuatorRegressor`.
- `Compute` returns Pinocchio RNEA(q, v, a) + J a + friction(v) + bias.
  Gravity is already included. A rotor inertia in the supplied model also
  contributes to RNEA. Supply only the additional inertia in J.
  For the arm benchmark, a driven whole-arm fit stores J and B in successive
  pairs after the first 10 × DoF entries of `full_parameters`. The exported
  URDF stores rigid inertias. The benchmark does not fit dry friction or bias.

Use SI units. Revolute joints use rad, rad/s, rad/s², N·m, kg·m² and
N·m·s/rad for q, v, a, effort, J and B. Prismatic equivalents use meters,
newtons and kilograms. Keep the vectors allocated as `Eigen::VectorXd`.
The update methods never resize them. They return false on wrong dimensions
or nonfinite inputs or results and leave the destination unchanged.
Discard that stale output on failure. No clamping, external wrench model,
controller or hardware transport is included. Callers own feedback, limits,
timing and failure handling. This API does not establish hard real-time deadlines.
