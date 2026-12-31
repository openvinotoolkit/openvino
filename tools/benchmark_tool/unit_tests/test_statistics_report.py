# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import tempfile
import unittest

from openvino.tools.benchmark.utils.statistics_report import (
    CsvStatisticsReport,
    JsonStatisticsReport,
    StatisticsReport,
)


class TestReportFolderCreation(unittest.TestCase):
    def test_missing_folder_is_created_for_csv_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "reports", "nested")
            report = CsvStatisticsReport(StatisticsReport.Config("no_counters", folder))
            report.add_parameters(StatisticsReport.Category.EXECUTION_RESULTS, [("a", "1")])

            report.dump()

            self.assertTrue(os.path.isfile(os.path.join(folder, "benchmark_report.csv")))

    def test_missing_folder_is_created_for_json_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "reports", "nested")
            report = JsonStatisticsReport(StatisticsReport.Config("no_counters", folder))
            report.add_parameters(StatisticsReport.Category.EXECUTION_RESULTS, [("a", "1")])

            report.dump()

            self.assertTrue(os.path.isfile(os.path.join(folder, "benchmark_report.json")))

    def test_existing_folder_is_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = CsvStatisticsReport(StatisticsReport.Config("no_counters", tmp))
            report.add_parameters(StatisticsReport.Category.EXECUTION_RESULTS, [("a", "1")])

            report.dump()

            self.assertTrue(os.path.isfile(os.path.join(tmp, "benchmark_report.csv")))


if __name__ == "__main__":
    unittest.main()
