# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import contextlib
import io
import unittest
from datetime import timedelta
from types import SimpleNamespace

import openvino as ov

from openvino.tools.benchmark.utils.utils import print_perf_counters_sort


def _make_prof_info(name, status, node_type, real_time, cpu_time, exec_type='jit'):
    return SimpleNamespace(
        node_name=name,
        status=status,
        node_type=node_type,
        real_time=real_time,
        cpu_time=cpu_time,
        exec_type=exec_type,
    )


class TestPrintPerfCountersSort(unittest.TestCase):
    def test_total_duration_over_one_second(self):
        perf_counts = [
            _make_prof_info('conv1', ov.ProfilingInfo.Status.EXECUTED, 'Convolution',
                            timedelta(milliseconds=600), timedelta(milliseconds=500)),
            _make_prof_info('relu1', ov.ProfilingInfo.Status.EXECUTED, 'Relu',
                            timedelta(milliseconds=600), timedelta(milliseconds=500)),
        ]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rows = print_perf_counters_sort([perf_counts])

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][3], 600000)
        self.assertEqual(rows[0][4], 500000)
        self.assertAlmostEqual(rows[0][5], 0.5)
        output = buf.getvalue()
        self.assertIn('1200.000 milliseconds', output)
        self.assertIn('1000.000 milliseconds', output)
        self.assertIn('50.00%', output)

    def test_exact_one_second_duration_does_not_divide_by_zero(self):
        perf_counts = [
            _make_prof_info('fc1', ov.ProfilingInfo.Status.EXECUTED, 'MatMul',
                            timedelta(seconds=1), timedelta(seconds=1)),
        ]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rows = print_perf_counters_sort([perf_counts])

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][3], 1000000)
        self.assertEqual(rows[0][4], 1000000)
        self.assertAlmostEqual(rows[0][5], 1.0)

    def test_zero_duration_does_not_divide_by_zero(self):
        perf_counts = [
            _make_prof_info('noop', ov.ProfilingInfo.Status.NOT_RUN, 'Const',
                            timedelta(0), timedelta(0)),
        ]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rows = print_perf_counters_sort([perf_counts], sort_flag='no_sort')

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][3], 0)
        self.assertAlmostEqual(rows[0][5], 0.0)

    def test_empty_perf_counts_list(self):
        rows = print_perf_counters_sort([])
        self.assertEqual(rows, [])


if __name__ == '__main__':
    unittest.main()
