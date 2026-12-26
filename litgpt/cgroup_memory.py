"""Read host memory charged to the training container (all its local ranks)."""
from pathlib import Path
from threading import Event, Lock, Thread


def memory_scope(proc=Path("/proc/self")):
    memberships = {}
    for line in (proc / "cgroup").read_text().splitlines():
        _, controllers, path = line.split(":", 2)
        memberships[controllers] = Path(path)
    for line in (proc / "mountinfo").read_text().splitlines():
        mount, fs = line.split(" - ", 1)
        kind, _, options = fs.split()[:3]
        if kind == "cgroup2" and "" in memberships:
            path = memberships[""]
            names = ("memory.max", "memory.current", "memory.peak")
        elif kind == "cgroup" and "memory" in options.split(","):
            path = next((p for c, p in memberships.items() if "memory" in c.split(",")), None)
            if path is None:
                continue
            names = ("memory.limit_in_bytes", "memory.usage_in_bytes", "memory.max_usage_in_bytes")
        else:
            continue
        root, target = (Path(p.replace(r"\040", " ")) for p in mount.split()[3:5])
        relative = path.relative_to(root) if path.is_relative_to(root) else path.relative_to("/")
        if ".." in relative.parts:
            continue
        leaf = target / relative
        scope, limit = None, None
        for directory in (leaf, *leaf.parents):
            if (directory / names[1]).is_file():
                value = (directory / names[0]).read_text().strip() if (directory / names[0]).is_file() else "max"
                bound = None if value == "max" or int(value) >= 2**60 else int(value)
                if scope is None or bound is not None and (limit is None or bound < limit):
                    scope, limit = directory, bound
            if directory == target:
                break
        if scope is not None:
            return scope, limit, names
    raise OSError("no readable memory cgroup for this process")


def report_memory():
    scope, limit, (_, current, peak) = memory_scope()
    print(f"Host memory cgroup={scope} limit_bytes={limit}")
    for name in (current, peak, "memory.events", "memory.oom_control", "memory.failcnt"):
        counter = scope / name
        if counter.is_file():
            print(f"{name}: " + ", ".join(counter.read_text().splitlines()))


class ContainerMemory:
    def __init__(self, *, periodic=True):
        self.periodic = periodic
        self.scope, self.limit, (_, self.current, self.peak) = memory_scope()
        self.kernel_peak = (self.scope / self.peak).is_file()
        self.high = 0
        self.run_high = 0
        self.window_high = 0
        self.lock = Lock()
        self.done = Event()
        self.sample()
        print(f"Host memory cgroup={self.scope} limit_bytes={self.limit} "
              f"peak_source={self.peak if self.kernel_peak else 'sampled (1s)'} peak_bytes={self.high} "
              f"sampled_run_peak_bytes={self.run_high}", flush=True)
        self.worker = Thread(target=self.monitor, daemon=True)
        self.worker.start()

    def sample(self, *, reset_window=False):
        with self.lock:
            current = int((self.scope / self.current).read_text())
            self.window_high = current if reset_window else max(self.window_high, current)
            self.run_high = max(self.run_high, current)
            peak = int((self.scope / self.peak).read_text()) if self.kernel_peak else current
            self.high = max(self.high, peak)
            return self.window_high

    def monitor(self):
        seconds = 0
        while not self.done.wait(1):
            self.sample()
            seconds += 1
            if self.periodic and seconds % 30 == 0:
                print(f"Host memory cgroup peak_bytes={self.high} limit_bytes={self.limit} "
                      f"sampled_run_peak_bytes={self.run_high}", flush=True)

    def finish(self):
        self.done.set()
        self.worker.join()
        self.sample()
        return {"train/container_memory_limit_bytes": self.limit,
                "train/container_host_peak_bytes": self.high,
                "train/container_host_sampled_run_peak_bytes": self.run_high,
                "train/container_host_peak_source": self.peak if self.kernel_peak else "sampled_1s"}


if __name__ == "__main__":
    try:
        report_memory()
    except OSError as exc:
        print(f"Host memory telemetry unavailable: {exc}")
