import pytest

from litgpt.cgroup_memory import ContainerMemory, memory_scope, report_memory


@pytest.mark.parametrize("version", [1, 2])
def test_container_memory(tmp_path, monkeypatch, capsys, version):
    mount = tmp_path / "mount"
    leaf = mount / "job"
    leaf.mkdir(parents=True)
    v2 = version == 2
    limit, usage, peak = (("memory.max", "memory.current", "memory.peak") if v2 else
                          ("memory.limit_in_bytes", "memory.usage_in_bytes", "memory.max_usage_in_bytes"))
    (tmp_path / "cgroup").write_text("0::/job" if v2 else "5:memory:/job")
    fs = "cgroup2 cgroup rw" if v2 else "cgroup memory rw,memory"
    (tmp_path / "mountinfo").write_text(f"10 0 0:1 / {mount} rw - {fs}")
    (leaf / limit).write_text("max" if v2 else str(2**63 - 4096))
    (leaf / usage).write_text("10")
    (mount / limit).write_text("100")
    (mount / usage).write_text("40")
    events = "memory.events" if v2 else "memory.oom_control"
    (mount / events).write_text("oom_kill 2\n")
    if not v2:
        (mount / peak).write_text("80")
    scope = memory_scope(tmp_path)
    assert scope[:2] == (mount, 100)
    monkeypatch.setattr("litgpt.cgroup_memory.memory_scope", lambda: scope)
    report_memory()
    output = capsys.readouterr().out
    assert f"Host memory cgroup={mount} limit_bytes=100" in output
    assert f"{usage}: 40" in output and f"{events}: oom_kill 2" in output
    monitor = ContainerMemory()
    (mount / usage).write_text("60")
    assert monitor.sample() == 60
    (mount / usage).write_text("30")
    assert monitor.sample(reset_window=True) == 30
    assert monitor.sample() == 30
    assert monitor.finish() == {"train/container_memory_limit_bytes": 100,
                                "train/container_host_peak_bytes": 60 if v2 else 80,
                                "train/container_host_sampled_run_peak_bytes": 60,
                                "train/container_host_peak_source": "sampled_1s" if v2 else peak}
