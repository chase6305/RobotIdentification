# ROS 2 gravity observer

The observer evaluates static holding efforts with the C++ [Feedforward
workspace](../robot_identification_pinocchio/README.md#gravity-friction-and-inverse-dynamics).
It publishes estimates for inspection. It never sends actuator commands.

## Build and run

Use a ROS 2 environment with a matching Pinocchio package. Humble was
tested with its packaged Pinocchio 4.1. Keep the benchmark's pip/cmeel
library directories out of the ROS environment. Mixing its TinyXML2 with
the system Fast DDS stack can cause a startup crash.

Run from the repository root after generating the arm demo. The example
starts with the unloaded model and preloads a second URDF for the payload.

```bash
source /opt/ros/humble/setup.bash
CMAKE_BUILD_PARALLEL_LEVEL=1 colcon build --executor sequential \
  --packages-up-to robot_identification_control
source install/setup.bash
ros2 run robot_identification_control gravity_observer --ros-args \
  -p model_path:="$PWD/build/arms-demo/pm01/nominal.urdf" \
  -p loaded_model_path:="$PWD/build/arms-demo/pm01/identified_payload.urdf"
```

For a constant load, set only `model_path` to the fitted URDF. Both models
use a fixed, upright base with gravity (0, 0, −9.81) m/s². For a switch,
supply corresponding models of the same mechanism in the same joint order.
The observer checks the names and order. The caller is responsible for
consistent physical axes and frames.

| Topic | Type | Behavior |
|---|---|---|
| `joint_states` | `sensor_msgs/msg/JointState` | Best effort, depth 1. Position in radians or meters. Extra joints allowed. |
| `payload_attached` | `std_msgs/msg/Bool` | Enabled with a second model in the default `flag` mode. True selects the loaded workspace. False restores the initial one. |
| `loaded_joint_states` | `sensor_msgs/msg/JointState` | Only in `state_topics` mode. Same input format and QoS as `joint_states`. |
| `gravity_effort` | `sensor_msgs/msg/JointState` | Reliable, depth 1. Model-order joint names and effort in N·m or N. Copies the source header. |

In the default `payload_mode:=flag`, the executor applies each load selection to subsequent
position callbacks. Publish the selection after discovery. The two topics
are asynchronous and carry no synchronized switching guarantee. Restarting
the node resets the selection to the base model.

### Select the model per sample

When the source knows the load state at acquisition, add
`-p payload_mode:=state_topics` to the two-model command above. Send each
sample once, on `joint_states` for the base model or `loaded_joint_states`
for the loaded model. Route all sources accordingly. If another node
continuously broadcasts every sample on `joint_states`, use remapping to
isolate the two inputs, for example

```bash
ros2 run robot_identification_control gravity_observer --ros-args \
  -p model_path:="$PWD/build/arms-demo/pm01/nominal.urdf" \
  -p loaded_model_path:="$PWD/build/arms-demo/pm01/identified_payload.urdf" \
  -p payload_mode:=state_topics \
  -r joint_states:=arm/empty -r loaded_joint_states:=arm/loaded
```

This mode requires two distinct resolved input topics and both model
paths. It has no subscription to `payload_attached`. The input topic determines
which model processes that sample even if callbacks from the two topics
arrive out of order. Both publish to the same `gravity_effort` output. Use
unique source stamps to associate estimates with samples. Best-effort
delivery can drop samples and there is no ordering across topics.

### Limits and validation

Missing, duplicate or empty
names, mismatched lengths and nonfinite selected positions suppress output.
There is no stale-data watchdog, interpolation, feedback, torque saturation
or automatic payload detection. The ROS transport and name mapping are
outside the preallocated numeric update.

Run `colcon test --packages-select robot_identification_control` and
`colcon test-result --verbose` to exercise local publication, remapping,
invalid inputs and both load transitions on a pendulum fixture.
