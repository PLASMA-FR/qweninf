import ctypes
import json
import mmap
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def integer(path):
    value = read(path)
    return int(value) if value and value.lstrip("-").isdigit() else None


def cgroup(pid="self"):
    entry = (read(f"/proc/{pid}/cgroup") or "").splitlines()
    base = Path("/sys/fs/cgroup")
    for line in entry:
        if line.startswith("0::"):
            candidate = base / line[3:].lstrip("/")
            if (candidate / "memory.current").exists():
                return candidate
    if (base / "memory.current").exists():
        return base
    raise RuntimeError("cgroup v2 memory controller unavailable")


def group_limit(name):
    group = cgroup()
    values = []
    while group.is_relative_to("/sys/fs/cgroup"):
        value = integer(group / name)
        if value is not None:
            values.append(value)
        group = group.parent
    return min(values, default=None)


def cores():
    allowed = sorted(os.sched_getaffinity(0))
    groups = {}
    for cpu in allowed:
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        groups.setdefault(
            (read(topo / "physical_package_id"), read(topo / "core_id") or cpu), []
        ).append(cpu)
    return [v[0] for v in groups.values()], allowed


def sensor_values(pattern, scale=1):
    return {
        str(p): v / scale
        for p in sorted(Path("/sys").glob(pattern))
        if (v := integer(p)) is not None
    }


def inventory():
    info = dict(
        line.split(":", 1)
        for line in (read("/proc/cpuinfo") or "").split("\n\n")[0].splitlines()
        if ":" in line
    )
    info = {k.strip(): v.strip() for k, v in info.items()}
    cache = Path("/sys/devices/system/cpu/cpu0/cache")
    physical, logical = cores()
    gpu = []
    for dev in Path("/sys/class/drm").glob("renderD*"):
        driver = dev / "device/driver"
        gpu.append(
            dict(
                device=dev.name,
                vendor=read(dev / "device/vendor"),
                pci=read(dev / "device/device"),
                driver=driver.resolve().name if driver.exists() else None,
            )
        )
    return dict(
        cpu=info.get("model name"),
        isa=info.get("flags", "").split(),
        physical_cpus=physical,
        allowed_cpus=logical,
        quota=read(cgroup() / "cpu.max"),
        product=read("/sys/class/dmi/id/product_name"),
        memory_max=group_limit("memory.max"),
        meminfo=(read("/proc/meminfo") or "").splitlines()[:3],
        kernel=platform.release(),
        cache=[
            {k: read(p / k) for k in ("type", "level", "size", "shared_cpu_list")}
            for p in sorted(cache.glob("index*"))
        ],
        gpu=gpu,
        drivers={
            n: shutil.which(n)
            for n in ("vulkaninfo", "clinfo", "sycl-ls", "zeinfo", "intel_gpu_top")
        },
        disks=json.loads(
            subprocess.check_output(
                ["lsblk", "-J", "-b", "-o", "NAME,TYPE,SIZE,ROTA,TRAN,MODEL"]
            )
        )["blockdevices"],
        temperature_c=sensor_values("class/thermal/thermal_zone*/temp", 1000),
    )


def profile_hardware(bandwidth_tool, model=None):
    info = inventory()
    info["bandwidth"] = json.loads(
        subprocess.check_output(
            [bandwidth_tool, str(min(4, len(info["physical_cpus"])))]
        )
    )
    if model:
        info["model_device"] = storage_probe(model)
    api_reports = {}
    if info["gpu"]:
        for name, flags in (
            ("vulkaninfo", ["--summary"]),
            ("clinfo", ["-l"]),
            ("sycl-ls", []),
            ("zeinfo", []),
        ):
            if info["drivers"][name]:
                try:
                    run = subprocess.run(
                        [name, *flags],
                        capture_output=True,
                        text=True,
                        errors="replace",
                        timeout=20,
                    )
                    api_reports[name] = {
                        "exit_code": run.returncode,
                        "report": (run.stdout + run.stderr)[:32768],
                    }
                except (subprocess.TimeoutExpired, OSError) as e:
                    api_reports[name] = {"error": str(e)}
    info["compute_apis"] = api_reports
    return info


def shards(model):
    if "-00001-of-" in model.name:
        import re

        match = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", model.name)
        if match:
            return [
                model.with_name(f"{match[1]}-{i:05d}-of-{match[2]}.gguf")
                for i in range(1, int(match[2]) + 1)
            ]
    return [model]


def residency(files, evict=False):
    page = mmap.PAGESIZE
    libc = ctypes.CDLL(None, use_errno=True)
    size = 0
    for path in files:
        with path.open("rb") as f:
            if evict:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as region:
                n = (len(region) + page - 1) // page
                flags = (ctypes.c_ubyte * n)()
                address = ctypes.addressof(ctypes.c_char.from_buffer(region))
                if libc.mincore(
                    ctypes.c_void_p(address), ctypes.c_size_t(len(region)), flags
                ):
                    raise OSError(ctypes.get_errno(), "mincore failed")
                size += sum(bytes(flags)) * page
    return size


def storage_probe(path):
    # Aligned uncached reads of existing model data only.
    flags = os.O_RDONLY | os.O_DIRECT
    try:
        fd = os.open(path, flags)
        try:
            with mmap.mmap(-1, 1 << 20) as buf:
                start = time.perf_counter()
                count = sum(os.readv(fd, [buf]) for _ in range(64))
                mbps = count / (time.perf_counter() - start) / 1e6
                latencies = []
                for i in range(64):
                    pos = (
                        (i * 2654435761) % max(1, os.fstat(fd).st_size // 4096)
                    ) * 4096
                    start = time.perf_counter()
                    os.preadv(fd, [memoryview(buf)[:4096]], pos)
                    latencies.append((time.perf_counter() - start) * 1e6)
                return dict(direct_MB_s=mbps, random_4k_median_us=sorted(latencies)[32])
        finally:
            os.close(fd)
    except OSError as e:
        return dict(unavailable=str(e))


def drm_clients(pid):
    """Per-client counters. Multiple open file descriptors may refer to one client."""
    result = {}
    for path in Path(f"/proc/{pid}/fdinfo").glob("*"):
        fields = {}
        for line in (read(path) or "").splitlines():
            key, sep, val = line.partition(":")
            if sep and key.startswith("drm-"):
                fields[key] = val.strip()
        if "drm-client-id" in fields:
            key = (fields.get("drm-pdev", ""), fields["drm-client-id"])
            result["/".join(key)] = fields
    return result
