# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Package: openvino
This module provides access to experimental functionality that is subject to change without prior notice.
"""

# flake8: noqa

from openvino._pyopenvino.experimental import disable_conversion
from openvino._pyopenvino.experimental import enable_conversion
from openvino._pyopenvino.experimental import evaluate_as_partial_shape
from openvino._pyopenvino.experimental import evaluate_both_bounds
from openvino._pyopenvino.experimental import is_conversion_disabled
from openvino._pyopenvino.experimental import set_element_type
from openvino._pyopenvino.experimental import set_tensor_type
