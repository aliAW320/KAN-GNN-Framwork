from types import SimpleNamespace

import pytest

from gnn_benchmark import gpu_scheduler as scheduler


def test_thermal_hysteresis():
    gate = scheduler.ThermalGate(80, 65)
    assert [gate.update(temp) for temp in (79, 80, 81, 79, 66, 65, 66)] == [
        False, True, True, True, True, False, False,
    ]


@pytest.mark.parametrize("utilization,free_mib,expect_overlap", [
    (79, 6000, True),
    (80, 6000, False),
    (79, 4000, False),
])
def test_overlap_vram_gates_and_exclusive_retry(monkeypatch, tmp_path, utilization, free_mib, expect_overlap):
    clock = [0]
    launches = []
    active = set()
    job_a, job_b, job_c = [(SimpleNamespace(id=name), tmp_path / name) for name in "abc"]
    cache = tmp_path / "cache"
    cache.touch()
    args = SimpleNamespace(device="cuda", gpu_poll_seconds=1, gpu_util_threshold=80,
                           gpu_parallel_free_mib=4096, gpu_reserve_mib=1536, gpu_resume_c=65)
    monkeypatch.setattr(scheduler.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(scheduler.time, "sleep", lambda _: clock.__setitem__(0, clock[0] + 1))
    monkeypatch.setattr(scheduler, "read_status",
                        lambda _: scheduler.GPUStatus(utilization, free_mib, 55))
    monkeypatch.setattr(scheduler, "host_memory_available", lambda: 8 * 1024**3)
    monkeypatch.setattr(scheduler.torch.cuda, "get_device_properties",
                        lambda _: SimpleNamespace(uuid="test", total_memory=16 * 1024**3))

    class FakeWorker:
        def __init__(self, context, *_):
            self.ready = context.Event()
            self.process = SimpleNamespace(is_alive=lambda: True)
            self.connection = self
            self.job = None

        def send(self, message):
            job, fraction = message
            self.name = job[0].id
            self.started = clock[0]
            self.ready.set()
            launches.append((self.name, fraction, set(active)))
            active.add(self.name)
            self.retryable = self.name == "b" and fraction < 1

        def poll(self):
            return clock[0] - self.started >= (5 if self.name == "a" else 1)

        def recv(self):
            active.remove(self.name)
            return {"status": "failed" if self.retryable else "completed"}, self.retryable

        def close(self):
            assert self.job is None

    monkeypatch.setattr(scheduler, "Worker", FakeWorker)
    results = list(scheduler.adaptive_results(
        [job_a, job_b, job_c], cache, [], "classification", {}, {}, args, scheduler.ThermalGate(80, 65),
    ))
    assert [(job[0].id, record["status"]) for job, record in results] == [
        ("a", "completed"), ("b", "completed"), ("c", "completed"),
    ]
    if expect_overlap:
        assert [name for name, _, _ in launches] == ["a", "b", "b", "c"]
        assert launches[1] == ("b", (6000 - 1536) / 16384, {"a"})
        assert launches[2] == ("b", 1.0, set())
    else:
        assert launches == [(name, 1.0, set()) for name in "abc"]
