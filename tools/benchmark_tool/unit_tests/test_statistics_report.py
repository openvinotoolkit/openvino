# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools' / 'benchmark_tool'))

from openvino.tools.benchmark.utils.statistics_report import (  # noqa: E402
    CsvStatisticsReport,
    JsonStatisticsReport,
    StatisticsReport,
)


@pytest.mark.parametrize('report_cls', [CsvStatisticsReport, JsonStatisticsReport])
def test_dump_creates_missing_report_folder(tmp_path, report_cls):
    folder = tmp_path / 'new_folder' / 'nested'
    assert not folder.exists()
    config = StatisticsReport.Config(report_type='no_counters', report_folder=str(folder))
    report = report_cls(config)
    report.dump()
    assert folder.is_dir()
    assert any(folder.iterdir())
