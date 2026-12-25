# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import os
import unittest
from datetime import timedelta
from tempfile import TemporaryDirectory

from openvino import ProfilingInfo
from openvino.tools.benchmark.utils.statistics_report import (
    JsonStatisticsReport,
    StatisticsReport,
    averageCntReport,
    detailedCntReport,
)


def make_profiling_info(node_name, node_type, real_time_us, cpu_time_us):
    info = ProfilingInfo()
    info.node_name = node_name
    info.node_type = node_type
    info.exec_type = 'ref_f32'
    info.status = ProfilingInfo.Status.EXECUTED
    info.real_time = timedelta(microseconds=real_time_us)
    info.cpu_time = timedelta(microseconds=cpu_time_us)
    return info


def make_request(real_time_us):
    # one infer request with three nodes; node times scale with real_time_us
    return [
        make_profiling_info('input', 'Parameter', 0, 0),
        make_profiling_info('matmul', 'MatMul', real_time_us, 2 * real_time_us),
        make_profiling_info('relu', 'Relu', real_time_us // 2, real_time_us),
    ]


class TestJsonPerformanceCounters(unittest.TestCase):
    def dump(self, report_type, prof_info_list):
        with TemporaryDirectory() as report_folder:
            report = JsonStatisticsReport(StatisticsReport.Config(report_type, report_folder))
            report.dump_performance_counters(prof_info_list)
            with open(os.path.join(report_folder, f'benchmark_{report_type}_report.json')) as f:
                return json.load(f)

    def test_average_report_has_every_node(self):
        report = self.dump(averageCntReport, [make_request(1000), make_request(3000)])

        self.assertEqual(report['report_type'], 'average')
        nodes = report['avg_performance']['nodes']
        self.assertEqual([node['name'] for node in nodes], ['input', 'matmul', 'relu'])
        self.assertEqual([node['real_time'] for node in nodes], ['0.000', '2.000', '1.000'])
        self.assertEqual([node['cpu_time'] for node in nodes], ['0.000', '4.000', '2.000'])
        self.assertEqual(report['avg_performance']['total_real_time'], '3.000')
        self.assertEqual(report['avg_performance']['total_cpu_time'], '6.000')

    def test_detailed_report_has_every_request(self):
        report = self.dump(detailedCntReport, [make_request(1000), make_request(3000)])

        self.assertEqual(report['report_type'], 'detailed')
        requests = report['detailed_performance']
        self.assertEqual(len(requests), 2)
        for request in requests:
            self.assertEqual([node['name'] for node in request['nodes']], ['input', 'matmul', 'relu'])
        self.assertEqual([request['total_real_time'] for request in requests], ['1.500', '4.500'])


if __name__ == '__main__':
    unittest.main()
