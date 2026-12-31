# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

from openvino import properties
from openvino.tools.benchmark import main


class TestDeviceOptions(unittest.TestCase):
    def device_config(self, *options):
        argv = ['benchmark_app', '-m', 'model.xml', '-d', 'CPU', '-lfile', *options]
        with patch('sys.argv', argv), patch.object(main, 'Benchmark') as benchmark, patch.object(main, 'next_step'):
            app = benchmark.return_value
            app.device = 'CPU'
            app.core.get_property.return_value = [
                properties.hint.performance_mode(),
                properties.inference_num_threads(),
                properties.hint.enable_cpu_pinning(),
            ]
            # Stop at compilation so the test needs neither a model file nor a CPU plugin.
            app.core.compile_model.side_effect = SystemExit(0)
            with self.assertRaises(SystemExit) as exit_status:
                main.main()
            self.assertEqual(exit_status.exception.code, 0)
            return app.core.compile_model.call_args.args[2]

    def test_cpu_options(self):
        short = self.device_config('-hint', 'none', '-nthreads', '2', '-pin', 'NO')
        long = self.device_config('--perf_hint', 'none', '--number_threads=2', '--infer_threads_pinning', 'NO')
        self.assertEqual(short[properties.inference_num_threads()], '2')
        self.assertEqual(short[properties.hint.enable_cpu_pinning()], 'NO')
        self.assertNotIn(properties.hint.performance_mode(), short)
        self.assertEqual(long, short)

    def test_performance_hint_and_requests(self):
        config = self.device_config('--perf_hint=latency', '--number_infer_requests', '2', '-api', 'async')
        self.assertEqual(config[properties.hint.performance_mode()], properties.hint.PerformanceMode.LATENCY)
        self.assertEqual(config[properties.hint.num_requests()], '2')

    def test_explicit_profiling_overrides_graph_dump_default(self):
        default = self.device_config('-exec_graph_path', 'graph.xml')
        self.assertTrue(default[properties.enable_profiling()])
        config = self.device_config('--perf_counts=false', '-exec_graph_path', 'graph.xml')
        self.assertFalse(config[properties.enable_profiling()])

    def test_sorted_counters_enable_profiling(self):
        config = self.device_config('--perf_counts_sort', 'sort')
        self.assertTrue(config[properties.enable_profiling()])
