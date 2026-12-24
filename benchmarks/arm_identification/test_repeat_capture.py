"""Boundary cases for the streaming repeat-capture verifier."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from capture_io import _MEDIAN_BLOCK_ROWS, write_median_raw
from check_repeat_capture import check_copy, check_median


class RepeatCaptureTest(unittest.TestCase):

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def capture(self, name, value, extra=""):
        path = self.root / name
        with path.open("w", encoding="utf-8") as stream:
            stream.write("time_s,q/j,tau/j\n")
            for t in range(_MEDIAN_BLOCK_ROWS):
                stream.write(f"{t},{value},0\n")
            stream.write(extra)
        return path

    def test_partial_block(self):
        t = _MEDIAN_BLOCK_ROWS
        first = self.capture("first", 1, f"{t},2,3\n")
        second = self.capture("second", 2, f"{t},4,5\n")
        median = self.capture("median", 1.5, f"{t},3,4\n")
        check_median(median, [first, second], ["j"])
        wrong = self.capture("wrong", 1.5, f"{t},3,5\n")
        with self.assertRaisesRegex(
                ValueError, f"incorrect median .*data row {t + 1}, tau/j"):
            check_median(wrong, [first, second], ["j"])

    def test_two_capture_writer(self):
        t = _MEDIAN_BLOCK_ROWS
        first = self.capture("first", -1, f"{t},-0,-5\n")
        second = self.capture("second", 2, f"{t},-0,2\n")
        expected = self.capture("expected", 0.5, f"{t},0,-1.5\n")
        output = self.root / "output"
        write_median_raw(output, [first, second], ["j"])
        self.assertEqual(output.read_bytes(), expected.read_bytes())

    def test_shared_timestamp_errors(self):
        t = _MEDIAN_BLOCK_ROWS
        for tail in (f"{t-1},1,0\n", f"{t+1},1,0\n{t},1,0\n"):
            with self.subTest(tail=tail):
                invalid = self.capture("invalid", 1, tail)
                with self.assertRaisesRegex(ValueError,
                                            "timestamps must increase"):
                    check_median(invalid, [invalid, invalid], ["j"])

    def test_truncated_at_block_boundary(self):
        short = self.capture("short", 1)
        long = self.capture("long", 1, f"{_MEDIAN_BLOCK_ROWS},1,0\n")
        for observed, repeat in ((short, long), (long, short)):
            with self.assertRaisesRegex(ValueError, "length mismatch"):
                check_median(observed, [observed, repeat], ["j"])

    def test_median_can_mask_a_timestamp_mismatch(self):
        t = _MEDIAN_BLOCK_ROWS
        aligned = self.capture("aligned", 1, f"{t},1,0\n")
        shifted = self.capture("shifted", 1, f"{t + 1},1,0\n")
        with self.assertRaisesRegex(ValueError,
                                    f"timestamp mismatch .*data row {t + 1}"):
            check_median(aligned, [aligned, aligned, shifted], ["j"])

    def test_extra_bytes_in_copy(self):
        first, second = self.root / "first", self.root / "second"
        first.write_bytes(b"a" * 65536)
        second.write_bytes(first.read_bytes() + b"b")
        with self.assertRaises(ValueError):
            check_copy(first, second)


if __name__ == "__main__":
    unittest.main()
