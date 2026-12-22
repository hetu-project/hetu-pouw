"""Read-only Linux NVML telemetry, Python standard library only.

All reading functions take an NVML physical index. Use physical_index(cuda_index)
once, before timing, to resolve a CUDA ordinal in this process. Only whole GPUs
are supported. The cumulative counter is in millijoules and is device-wide.
"""
import ctypes as C
import os
from threading import RLock


class NVError(RuntimeError):
    """Required device identity or telemetry could not be obtained."""


_U, _I, _H = C.c_uint, C.c_int, C.c_void_p
_E = C.c_ulonglong
_P = C.POINTER
_lock = RLock()
_nv = None
_cuda = None
_handles = {}


def _library(name):
    try:
        return C.CDLL(name)
    except OSError as exc:
        raise NVError(f"Cannot load {name} ({exc})") from exc


def _bind(lib, name, *args, required=True):
    fn = getattr(lib, name, None)
    if fn is None:
        if required:
            raise NVError(f"Missing driver symbol {name}")
        return None
    fn.argtypes, fn.restype = list(args), _I
    return fn


def _check(rc, operation):
    if rc:
        api = "CUDA" if operation.startswith('cu') else "NVML"
        raise NVError(f"{operation} failed ({api} code {rc})")


def _index(index):
    if type(index) is not int or not 0 <= index <= 0x7fffffff:
        raise ValueError("GPU index must be a nonnegative integer")
    return index


def init():
    """Initialize once. No CUDA context is required to read a physical index."""
    global _nv
    with _lock:
        if _nv is not None:
            return
        lib = _library("libnvidia-ml.so.1")
        start = _bind(lib, "nvmlInit_v2")
        _bind(lib, "nvmlShutdown")
        _bind(lib, "nvmlDeviceGetHandleByIndex_v2", _U, _P(_H))
        _bind(lib, "nvmlDeviceGetTotalEnergyConsumption", _H, _P(_E))
        _bind(lib, "nvmlDeviceGetTemperature", _H, _U, _P(_U), required=False)
        _bind(lib, "nvmlDeviceGetPowerUsage", _H, _P(_U), required=False)
        _check(start(), "nvmlInit_v2")
        _nv = lib


def shutdown():
    """Release this module's NVML reference. Safe to call twice."""
    global _nv
    with _lock:
        if _nv is not None:
            _check(_nv.nvmlShutdown(), "nvmlShutdown")
            _handles.clear()
            _nv = None


def _handle(index):
    _index(index)
    if _nv is None:
        init()
    if index not in _handles:
        h = _H()
        rc = _nv.nvmlDeviceGetHandleByIndex_v2(index, C.byref(h))
        _check(rc, f"nvmlDeviceGetHandleByIndex_v2({index})")
        if not h.value:
            raise NVError(f"No NVML handle for physical GPU {index}")
        _handles[index] = h
    return _handles[index]


def energy_mj(index):
    """Read the required unsigned 64-bit hardware counter. Never estimate."""
    with _lock:
        h = _handle(index)
        value = _E(-1)
        rc = _nv.nvmlDeviceGetTotalEnergyConsumption(h, C.byref(value))
        _check(rc, f"nvmlDeviceGetTotalEnergyConsumption({index})")
        if value.value == _E(-1).value:
            raise NVError(f"No energy reading for physical GPU {index}")
        return value.value


def _optional(index, name, *args):
    with _lock:
        h = _handle(index)
        fn = getattr(_nv, name, None)
        if fn is None:
            return None
        out = _U(-1)
        rc = fn(h, *args, C.byref(out))
        if rc in (3, 4, 13, 21):  # unsupported, restricted, absent function, no data
            return None
        _check(rc, f"{name}({index})")
        return None if out.value == _U(-1).value else out.value


def temp_c(index):
    """GPU temperature in degrees Celsius or None when unavailable."""
    return _optional(index, "nvmlDeviceGetTemperature", 0)


def power_mw(index):
    """Optional device power telemetry in milliwatts, never used for energy."""
    return _optional(index, "nvmlDeviceGetPowerUsage")


def uuid(index):
    """Return the physical GPU UUID reported by NVML."""
    with _lock:
        h = _handle(index)
        buf = C.create_string_buffer(128)
        get = _bind(_nv, "nvmlDeviceGetUUID", _H, _P(C.c_char), _U)
        _check(get(h, buf, len(buf)), "nvmlDeviceGetUUID")
        name = buf.value.decode("ascii")
        if not name.startswith("GPU-"):
            raise NVError(f"Physical GPU identity unavailable for index {index}")
        return name


def physical_index(cuda_index=0):
    """Map a process CUDA ordinal by driver UUID, honoring visibility and order.

    Numeric CUDA_VISIBLE_DEVICES entries are CUDA ordinals and may differ
    from NVML indices. Fail closed on MIG, driver errors or an identity mismatch.
    """
    global _cuda
    with _lock:
        _index(cuda_index)
        init()
        if _cuda is None:
            lib = _library("libcuda.so.1")
            _check(_bind(lib, "cuInit", _U)(0), "cuInit")
            _cuda = lib
        dev = _I()
        get = _bind(_cuda, "cuDeviceGet", _P(_I), _I)
        _check(get(C.byref(dev), cuda_index), f"cuDeviceGet({cuda_index})")
        # v2 distinguishes a MIG device UUID from its parent's UUID.
        uid = (_U8 * 16)()
        get_id = _bind(_cuda, "cuDeviceGetUuid_v2", _P(_U8), _I)
        _check(get_id(uid, dev.value), "cuDeviceGetUuid_v2")
        s = bytes(uid).hex()
        token = f"GPU-{s[:8]}-{s[8:12]}-{s[12:16]}-{s[16:20]}-{s[20:]}"
        h = _H()
        by_id = _bind(_nv, "nvmlDeviceGetHandleByUUID", C.c_char_p, _P(_H))
        rc = by_id(token.encode("ascii"), C.byref(h))
        if rc or not h.value:
            raise NVError(f"CUDA {cuda_index} has no matching whole NVML GPU "
                          f"({token}, NVML code {rc}). MIG is unsupported.")
        idx = _U(-1)
        get_index = _bind(_nv, "nvmlDeviceGetIndex", _H, _P(_U))
        _check(get_index(h, C.byref(idx)), "nvmlDeviceGetIndex")
        if uuid(idx.value).lower() != token.lower():
            raise NVError(f"CUDA {cuda_index} and NVML {idx.value} UUIDs differ")
        return idx.value


_U8 = C.c_ubyte


def snapshot(index):
    """One required energy reading and two optional readings, in sequence."""
    with _lock:
        return dict(index=index, energy_mj=energy_mj(index), temp_c=temp_c(index),
                    power_mw=power_mw(index))


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--physical", type=int, help="physical NVML index")
    group.add_argument("--cuda", type=int, help="process CUDA ordinal")
    args = parser.parse_args()
    try:
        init()
        i = args.physical if args.physical is not None else physical_index(args.cuda)
        print(json.dumps(dict(snapshot(i), uuid=uuid(i), cuda_index=args.cuda,
                              CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"))))
    except (NVError, ValueError) as err:
        parser.exit(1, f"nvenergy error: {err}\n")
    finally:
        shutdown()
