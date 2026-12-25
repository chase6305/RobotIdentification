"""Run a local ROS 2 observer with a one-joint analytical fixture."""

import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

os.environ["ROS_LOCALHOST_ONLY"] = "1"

import rclpy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool


def model(path, mass):
    path.write_text(f"""<robot name="pendulum">
      <link name="base"/>
      <link name="rod"><inertial><mass value="{mass}"/>
        <origin xyz="0.5 0 0"/>
        <inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/>
      </inertial></link>
      <joint name="pitch" type="revolute">
        <parent link="base"/><child link="rod"/><axis xyz="0 1 0"/>
        <limit lower="-3" upper="3" effort="30" velocity="10"/>
      </joint>
    </robot>""")


def run(executable, directory):
    namespace = f"/observer_test_{os.getpid()}"
    base, loaded = directory / "empty.urdf", directory / "loaded.urdf"
    model(base, 1)
    model(loaded, 2)
    node = rclpy.create_node("probe", namespace=namespace)
    state = node.create_publisher(JointState, "joint_states", 1)
    switch = node.create_publisher(Bool, "payload_attached", 1)
    received = []
    node.create_subscription(JointState, "gravity_effort", received.append, 10)
    proc = subprocess.Popen([
        executable, "--ros-args", "-r", f"__ns:={namespace}", "-p",
        f"model_path:={base}", "-p", f"loaded_model_path:={loaded}"
    ])

    def wait(condition, publish=lambda: None):
        deadline = time.monotonic() + 6
        while not condition():
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("observer failed or timed out")
            publish()
            rclpy.spin_once(node, timeout_sec=.05)

    def check(seq, names, positions, expected, flag=None):
        sample = JointState(name=names, position=positions)
        sample.header.stamp.sec = seq
        sample.header.frame_id = "base"

        def publish():
            if flag is not None:
                switch.publish(Bool(data=flag))
            state.publish(sample)

        def matched():
            return any(
                r.header == sample.header and r.name == ["pitch"] and
                len(r.effort) == 1 and abs(r.effort[0] - expected) < 1.e-10
                for r in received)

        wait(matched, publish)

    try:
        wait(lambda: state.get_subscription_count() and switch.
             get_subscription_count() and node.count_publishers("gravity_effort"
                                                               ))
        check(1, ["pitch"], [0.], -4.905)
        check(2, ["extra", "pitch"], [.5, 0.], -9.81, True)
        for names, q in [(["extra"], [0.]), (["pitch", "pitch"], [0., 1.]),
                         (["pitch"], [math.nan]), (["pitch"], [])]:
            bad = JointState(name=names, position=q)
            for _ in range(3):
                state.publish(bad)
                rclpy.spin_once(node, timeout_sec=.04)
        check(3, ["pitch", "extra"], [math.pi / 3, 0.], -2.4525, False)
        if any(r.header.stamp.sec == 0 for r in received):
            raise RuntimeError("invalid sample produced an effort")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        node.destroy_node()


if __name__ == "__main__":
    rclpy.init(args=[])
    try:
        with tempfile.TemporaryDirectory() as folder:
            run(sys.argv[1], Path(folder))
    finally:
        rclpy.shutdown()
