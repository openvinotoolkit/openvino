# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from openvino.tools.benchmark.utils.utils import get_number_iterations


def test_niter_is_aligned_to_number_of_shapes():
    assert get_number_iterations(10, 2, 4, "async") == 12
