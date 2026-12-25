# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0


"""Keep vLLM's busy host threads off OV's cores.

engine_core_plan (OV_ENGINE_CORE_PLACEMENT, default on): the EngineCore gets a core of its own, see its docstring.
install (OV_RESERVED_HOST_CORES, default 0: off; 2 reserves two cores): the older, worker-side reservation.

Two vLLM threads stay busy while OV infers: the worker's main thread, which calls infer(), and the EngineCore's
scheduler. On an OV core either one makes that core's OV thread a straggler in every parallel op. The main thread is
OpenMP thread 0, which libgomp re-binds to the first CPU of vLLM's bind list (GOMP_CPU_AFFINITY), so its core is
reserved where it is. The EngineCore is pinned to the other reserved cores: E-cores on hybrid CPUs, whose P-cores
OV's latency mode keeps to, else the last physical cores of the worker's CPU set. OV gets the rest.
"""

import logging
import os

logger = logging.getLogger(__name__)

_SYS_CPU = "/sys/devices/system/cpu"


def _parse_list(text: str) -> "list[int]":
    """A CPU list such as "0-3,8,10-11", in its order."""
    cpus: list[int] = []
    for part in filter(None, text.strip().split(",")):
        lo, _, hi = part.partition("-")
        cpus.extend(range(int(lo), int(hi or lo) + 1))
    return cpus


def _read_list(path: str) -> "set[int]":
    try:
        return set(_parse_list(open(path).read()))
    except OSError:
        return set()


def _core_of(cpu: int) -> "frozenset[int]":
    return frozenset(_read_list(f"{_SYS_CPU}/cpu{cpu}/topology/thread_siblings_list") or {cpu})


def _physical_cores(cpus: "set[int]") -> "list[frozenset[int]]":
    """Physical cores with a CPU in `cpus`, ordered by their first CPU."""
    return sorted({_core_of(cpu) for cpu in cpus}, key=min)


def plan(bind: "list[int]", reserve: int) -> "tuple[int, list[int], list[int], list[int]] | None":
    """(OV thread count, OV's CPUs, main thread's CPUs, EngineCore's CPUs) for the worker's bind list, or None."""
    if reserve <= 0 or not bind:
        return None
    cpus = set(bind)
    main_core = _core_of(bind[0]) & cpus
    rest = cpus - main_core
    e_cores = _read_list("/sys/devices/cpu_atom/cpus") & rest
    if e_cores and _read_list("/sys/devices/cpu_core/cpus") & cpus:
        # Hybrid: the EngineCore takes E-cores, which OV's latency mode doesn't use anyway.
        engine = {cpu for core in _physical_cores(e_cores)[:reserve - 1] for cpu in core} & rest
        ov_cpus = rest - engine
        ov_threads = len(_physical_cores(ov_cpus - e_cores))
    else:
        cores = _physical_cores(rest)
        # Too few cores: the reservation would cost more than the contention it removes.
        if len(cores) + 1 <= 2 * reserve:
            return None
        # A busy SMT sibling still shares its core with an OV thread (measured: half the gain), so whole cores.
        engine = {cpu for core in cores[len(cores) - (reserve - 1):] for cpu in core} if reserve > 1 else set()
        ov_cpus = rest - engine
        ov_threads = len(_physical_cores(ov_cpus))
    return ov_threads, sorted(ov_cpus), sorted(main_core), sorted(engine or main_core)


# Fewer physical cores than this in the worker's bind list: taking one for the EngineCore costs more than it saves.
_ENGINE_CORE_MIN_CORES = 16


def engine_core_plan(bind: "list[int]", allowed: "set[int]", reserved: "list[int] | None" = None,
                     min_cores: int = _ENGINE_CORE_MIN_CORES) -> "tuple[list[int], list[int]] | None":
    """(worker bind list, EngineCore CPUs) that keep the busy-polling EngineCore off the worker's cores, or None.

    The EngineCore spins on its message queue for the whole step; on any CPU of a worker core, including its SMT
    sibling, it slows that core's thread in every parallel op. In order of preference it gets: a physical core in
    `allowed` (its launch mask) that the bind list doesn't touch; vLLM's own reserved CPUs (auto binding); or the last
    physical core of the bind list, which the worker then gives up (only if it has at least `min_cores` cores).
    """
    if not bind:
        return None
    bind_cores = _physical_cores(set(bind))
    used = set().union(*bind_cores)
    free_cores = [core for core in _physical_cores(allowed - used) if core <= allowed]
    if free_cores:
        # The free core closest to the bind list, i.e. on its NUMA node or the next one, not CPU 0 by default.
        nearest = min(free_cores, key=lambda core: min(abs(cpu - c) for cpu in core for c in (bind[0], bind[-1])))
        return list(bind), sorted(nearest)
    if reserved:
        host = {cpu for core in _physical_cores(set(reserved)) for cpu in core} & allowed
        if host and not host & set(bind):
            return list(bind), sorted(host)
    if len(bind_cores) < min_cores:
        return None
    last = bind_cores[-1]
    return [cpu for cpu in bind if cpu not in last], sorted(last & allowed or last & set(bind))


def pin_process(cpus: "list[int]", pid: int = 0) -> int:
    """Pin every existing thread of `pid` (0: this process) to `cpus`; returns how many were pinned.

    Threads created later inherit the pin.
    """
    pid = pid or os.getpid()
    pinned = 0
    for tid in os.listdir(f"/proc/{pid}/task"):
        try:
            os.sched_setaffinity(int(tid), cpus)
            pinned += 1
        except OSError:
            pass
    return pinned


def _bind_list() -> "list[int]":
    """The worker's CPUs in vLLM's binding order (its OpenMP thread i goes to entry i)."""
    bind = os.environ.get("VLLM_CPU_OMP_THREADS_BIND", "")
    if bind and bind not in ("auto", "nobind") and "|" not in bind:
        return _parse_list(bind)
    gomp = os.environ.get("GOMP_CPU_AFFINITY", "")
    if gomp:
        return [int(c) for c in gomp.replace(",", " ").split() if c.isdigit()]
    return sorted(os.sched_getaffinity(0))


def _load_cpu_plugin() -> None:
    """Compile and run a one-op model, so the CPU plugin and its thread pool exist."""
    import numpy as np
    import openvino as ov
    import openvino.opset13 as op
    param = op.parameter([1, 64], ov.Type.f32)
    ov.Core().compile_model(ov.Model([op.relu(param)], [param]), "CPU")(np.zeros((1, 64), np.float32))


def install() -> None:
    """Size OV's thread pool to the worker's cores minus the reserved ones; call before OV's first use."""
    if "OV_INFERENCE_NUM_THREADS" in os.environ:
        return  # the user sized OV's pool themselves
    reserve = int(os.environ.get("OV_RESERVED_HOST_CORES", "0"))
    try:
        result = plan(_bind_list(), reserve)
    except Exception as e:
        logger.debug("[OV plugin] host-core reservation skipped: %s", e)
        return
    if result is None:
        return
    ov_threads, ov_cpus, _, engine_cpus = result
    os.environ["OV_INFERENCE_NUM_THREADS"] = str(ov_threads)
    # OV's CPU plugin takes its CPU map from this thread's affinity when it first loads: narrow it for that only.
    # Restoring it at once keeps libgomp, which bases its places on this mask, binding this thread to its own core.
    saved = os.sched_getaffinity(0)
    os.sched_setaffinity(0, ov_cpus)
    try:
        _load_cpu_plugin()
    finally:
        os.sched_setaffinity(0, saved)
    # In vLLM's multiprocess executor the EngineCore is this worker's parent.
    ppid, pinned = os.getppid(), 0
    try:
        if open(f"/proc/{ppid}/comm").read().startswith("VLLM::EngineCor"):
            for tid in os.listdir(f"/proc/{ppid}/task"):
                try:
                    os.sched_setaffinity(int(tid), engine_cpus)
                    pinned += 1
                except OSError:
                    pass
    except OSError:
        pass
    logger.info("[OV plugin] OV threads %d on CPUs %d-%d; EngineCore (%d threads) on %s; "
                "OV_RESERVED_HOST_CORES=0 disables", ov_threads, ov_cpus[0], ov_cpus[-1], pinned, engine_cpus)
