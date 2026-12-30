# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import builtins
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from openvino import Type

entered = threading.Event()
release = threading.Event()
original_import = builtins.__import__


def delayed_import(name, *args, **kwargs):
    if (
        threading.current_thread().name == "dtype_initializer"
        and not entered.is_set()
        and (name == "numpy" or name.startswith("numpy."))
    ):
        entered.set()
        assert release.wait(timeout=10)

    return original_import(name, *args, **kwargs)


def first_access():
    threading.current_thread().name = "dtype_initializer"
    return Type.f32.to_dtype()


def second_access():
    assert entered.wait(timeout=10)
    release.set()
    return Type.f32.to_dtype()


if __name__ == "__main__":
    sys.setswitchinterval(60.0)
    builtins.__import__ = delayed_import

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(first_access)
        second = executor.submit(second_access)

        assert first.result() == np.dtype("float32")
        assert second.result() == np.dtype("float32")
