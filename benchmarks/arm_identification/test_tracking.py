"""Small deterministic tracking tests without a capture or a native build."""

from dataclasses import replace
import unittest
import io
import csv

import mujoco
import numpy as np

from compare_tracking import TrackingExperiment, reference_points
from load_cycle import LoadCycle
from simulation import ArmDynamics
from sweep_tracking import timing_summary


class TrackingTest(unittest.TestCase):

    def setUp(self):
        model = mujoco.MjModel.from_xml_string("""
          <mujoco>
            <worldbody>
              <body name="tool">
                <joint name="yaw" axis="0 0 1"/>
                <geom type="sphere" size=".1" pos=".5 0 0" mass="1"/>
              </body>
            </worldbody>
          </mujoco>""")
        arm = ArmDynamics._named_model(model, ["yaw"], "test")
        cycle = LoadCycle({
            0: arm,
            3: arm,
            7: arm
        }, np.array([1.]), "tool", np.array([.5, 0., 0.]), 10,
                          model.opt.timestep, 3, 7)
        q = np.zeros((11, 1))
        v = np.full_like(q, .1)
        points = reference_points(arm, q, cycle.parent, cycle.center)
        self.experiment = TrackingExperiment(cycle, q, v, points,
                                             {"full": np.full_like(q, -4.)},
                                             {"full": np.full_like(q, 4.)},
                                             "test")

    def test_prefix_velocity_and_saturation(self):
        ex = self.experiment
        fixed = replace(ex,
                        cycle=replace(ex.cycle,
                                      plants={0: ex.cycle.plants[0]},
                                      attach_step=None,
                                      detach_step=None),
                        loaded=ex.empty,
                        empty={})
        expected, _ = fixed.run("full", 0)
        switched = replace(ex, loaded=ex.empty)
        trace, metrics = switched.run("full", 1)
        np.testing.assert_array_equal(expected, trace)
        self.assertEqual(metrics["saturated_steps"], 10)
        # Analytic distance of two points on a circle of radius 0.5 metres.
        np.testing.assert_allclose(trace[:, -1],
                                   abs(np.sin(trace[:, 1] / 2)) * 1000.)
        for delay, summary in zip((2, 0, 1),
                                  ex.sweep("full", [2, 0, 1]),
                                  strict=True):
            trace, metrics = ex.run("full", delay)
            self.assertEqual(summary["saturated_steps"], 10)
            self.assertEqual(summary["point_rmse_mm"], metrics["point_rmse_mm"])
            command = np.ones(11)
            command[3 + delay:7 + delay] = -1
            np.testing.assert_array_equal(trace[:, 2], command)

    def test_separate_switches(self):
        ex = self.experiment
        pairs = [(1, 2), (1, 0), (0, 2), (1, 1), (3, 0)]
        for (on, off), metrics in zip(pairs,
                                      ex.pickup_simulator([3, 4], 4)(3, pairs),
                                      strict=True):
            trace, plain = ex.run("full", on, detach_delay=off)
            command = np.ones(11)
            command[3 + on:7 + off] = -1
            np.testing.assert_array_equal(trace[:, 2], command)
            self.assertEqual(metrics, plain)
            if on == off:
                np.testing.assert_array_equal(trace, ex.run("full", on)[0])
        for pair in [(-1, 1), (4, 0), (1, 3), (0, -1)]:
            with self.assertRaises(ValueError):
                list(ex.pickup_simulator([3], 4)(3, [pair]))

    def test_single_switch(self):
        ex = self.experiment
        for on, off, start, stop in [(None, 7, 0, 8), (3, None, 4, 11)]:
            event = on or off
            cycle = replace(ex.cycle,
                            plants={i: ex.cycle.plants[i] for i in (0, event)},
                            attach_step=on,
                            detach_step=off)
            expected = np.full((11, 1), 4.)
            expected[start:stop] = -4.
            np.testing.assert_array_equal(
                replace(ex, cycle=cycle).terms("full", 1), expected)

    def test_invalid_events(self):
        ex = self.experiment
        for on, off in ((0, 4), (4, 4), (5, 4), (1, 10)):
            with self.assertRaises(ValueError):
                ex.with_events(on, off)
        for delay in (-1, 3):
            with self.assertRaises(ValueError):
                ex.terms("full", delay)


class TimingTest(unittest.TestCase):

    def test_worst_over_prefix_and_saturation(self):
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow([
            "attach_step", "detach_step", "delay_steps", "peak_point_error_mm",
            "saturated_steps"
        ])
        # At bound 2 both starts tie, although the second has a smaller
        # error at delay 2. Earlier peaks still count.
        for on, peaks, saturated in [(5, [2, 3, 1, 2], [4]),
                                     (7, [3, 1, 1, 2], [6])]:
            for delay, peak in zip(range(0, 8, 2), peaks):
                writer.writerow(
                    [on, on + 3, delay, peak,
                     int(delay in saturated)])
        stream.seek(0)
        output = io.StringIO()
        timing_summary(stream, output, [5, 7], range(0, 8, 2), 3)
        output.seek(0)
        self.assertEqual(
            list(csv.reader(output))[1:],
            [["0", "5", "8", "0", "2.0"], ["2", "5", "8", "2", "3.0"],
             ["4", "7", "10", "0", "3.0"], ["6", "", "", "", ""]])
        with self.assertRaises(ValueError):
            timing_summary(io.StringIO(stream.getvalue()), io.StringIO(),
                           [5, 7], range(4), 3)


if __name__ == "__main__":
    unittest.main()
