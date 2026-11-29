"""Run a bounded second CUDA job and pause workers during GPU cooldown."""

from collections import deque
from dataclasses import dataclass
import multiprocessing as mp
from pathlib import Path
import signal
import subprocess
import time
import traceback

import torch

from .engine import train_one


@dataclass(frozen=True)
class GPUStatus:
    utilization: int
    free_mib: int
    temperature: int


def read_status(gpu_id):
    result = subprocess.run(
        ["nvidia-smi", "--id=" + gpu_id,
         "--query-gpu=utilization.gpu,memory.free,temperature.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=4, check=True,
    )
    status = GPUStatus(*(int(field.strip()) for field in result.stdout.strip().split(",")))
    if not 0 <= status.utilization <= 100 or status.free_mib < 0 or status.temperature <= 0:
        raise ValueError("GPU telemetry is out of range")
    return status


def host_memory_available():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


@dataclass
class ThermalGate:
    pause_at: int
    resume_at: int
    cooling: bool = False

    def update(self, temperature):
        self.cooling = temperature > self.resume_at if self.cooling else temperature >= self.pause_at
        return self.cooling


def run_attempt(train, job, inputs, options, checkpoint_metadata, **callbacks):
    candidate, result_path = job
    started = time.perf_counter()
    try:
        result = train(
            candidate, *inputs, **options,
            checkpoint_path=result_path.with_name(f"{result_path.stem}-best.pt"),
            checkpoint_metadata=checkpoint_metadata, **callbacks,
        )
        return {"status": "completed", **result}, False
    except Exception as error:
        oom = isinstance(error, torch.cuda.OutOfMemoryError) or (
            isinstance(error, RuntimeError) and any(message in str(error) for message in (
                "CUDA out of memory", "CUBLAS_STATUS_ALLOC_FAILED", "CUDNN_STATUS_ALLOC_FAILED",
            ))
        )
        return {
            "status": "failed", "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(), "seconds": time.perf_counter() - started,
        }, oom


def worker_main(connection, permit, ready, cache_file, splits, kind, options, metadata):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    graphs, _, _ = torch.load(cache_file, weights_only=False)
    device = torch.device(options["device"])
    while True:
        job, fraction = connection.recv()
        permit.wait()

        def train_with_budget(*train_args, **train_kwargs):
            index = device.index if device.index is not None else torch.cuda.current_device()
            torch.cuda.set_device(index)
            torch.cuda.set_per_process_memory_fraction(fraction, index)
            return train_one(*train_args, **train_kwargs)

        record, oom = run_attempt(
            train_with_budget, job, (graphs, splits, kind), options, metadata,
            wait_for_gpu=permit.wait, on_first_batch=ready.set,
        )
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        connection.send((record, oom))


class Worker:
    def __init__(self, context, permit, *worker_args):
        self.connection, child = context.Pipe()
        self.ready = context.Event()
        self.process = context.Process(target=worker_main, args=(child, permit, self.ready, *worker_args))
        try:
            self.process.start()
        finally:
            child.close()
        self.job = None
        self.shared = False

    def close(self):
        self.connection.close()
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(timeout=5)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.process.close()


def adaptive_results(jobs, cache_file, splits, kind, options, metadata, args, thermal):
    """Yield final results. Defer VRAM conflicts and retry them in isolation."""
    pending = deque(jobs)
    solo = set()
    workers = []
    context = mp.get_context("spawn")
    permit = context.Event()
    properties = torch.cuda.get_device_properties(args.device)
    gpu_id = "GPU-" + str(properties.uuid).removeprefix("GPU-")
    total_mib = properties.total_memory / (1024 * 1024)
    host_need = 2 * cache_file.stat().st_size + 3 * 1024**3
    next_poll = 0.0
    low_samples = failures = 0
    terminal_failure = False
    status = None
    try:
        while pending or any(worker.job for worker in workers):
            now = time.monotonic()
            if now >= next_poll:
                next_poll = now + args.gpu_poll_seconds
                try:
                    status = read_status(gpu_id)
                except (OSError, subprocess.SubprocessError, ValueError, TypeError) as error:
                    permit.clear()
                    status = None
                    low_samples = 0
                    failures += 1
                    print(f"GPU telemetry unavailable ({failures}/3): {error}", flush=True)
                    if failures >= 3:
                        raise RuntimeError("GPU telemetry unavailable; training stopped with pending jobs") from error
                else:
                    failures = 0
                    was_cooling = thermal.cooling
                    if thermal.update(status.temperature):
                        permit.clear()
                        if not was_cooling:
                            print(f"GPU {status.temperature}°C: pausing batches until {args.gpu_resume_c}°C", flush=True)
                    else:
                        permit.set()
                        if was_cooling:
                            print(f"GPU cooled to {status.temperature}°C: resuming training", flush=True)
                    low_samples = low_samples + 1 if (
                        any(worker.job and worker.ready.is_set() for worker in workers)
                        and not thermal.cooling and status.utilization < args.gpu_util_threshold
                        and status.free_mib >= args.gpu_parallel_free_mib
                    ) else 0

            for worker in workers:
                if not worker.process.is_alive():
                    raise RuntimeError(f"Training worker exited with code {worker.process.exitcode}; "
                                       "its unfinished job remains pending")
                if worker.job is None or not worker.connection.poll():
                    continue
                record, oom = worker.connection.recv()
                job = worker.job
                worker.job = None
                if oom and worker.shared:
                    solo.add(job[1])
                    pending.appendleft(job)
                    print(f"VRAM conflict: {job[0].id}; queued for an exclusive retry", flush=True)
                else:
                    if record["status"] != "completed":
                        terminal_failure = True
                    yield job, record

            active = [worker for worker in workers if worker.job is not None]
            if terminal_failure and not active:
                return
            if pending and not terminal_failure and status is not None and not thermal.cooling:
                exclusive = pending[0][1] in solo
                active_exclusive = any(worker.job[1] in solo for worker in active)
                if not active and exclusive:
                    for worker in workers:
                        worker.close()
                    workers.clear()
                launch_primary = not active and status.free_mib >= args.gpu_reserve_mib
                launch_secondary = (
                    len(active) == 1 and not exclusive and not active_exclusive
                    and active[0].ready.is_set()
                    and low_samples >= 2 and host_memory_available() >= host_need
                )
                if launch_primary or launch_secondary:
                    worker = next((worker for worker in workers if worker.job is None), None)
                    if worker is None:
                        worker = Worker(context, permit, cache_file, splits, kind, options, metadata)
                        workers.append(worker)
                    worker.job = pending.popleft()
                    worker.shared = launch_secondary
                    worker.ready.clear()
                    fraction = 1.0
                    if launch_secondary:
                        active[0].shared = True
                        fraction = min(1.0, (status.free_mib - args.gpu_reserve_mib) / total_mib)
                    worker.connection.send((worker.job, fraction))
                    label = "overlap" if launch_secondary else "exclusive retry" if exclusive else "primary"
                    print(f"GPU {label}: {worker.job[0].id} "
                          f"({status.utilization}% utilization, {status.free_mib} MiB free)", flush=True)
                    low_samples = 0
                    next_poll = min(next_poll, now + args.gpu_poll_seconds)
            time.sleep(0.25)
    finally:
        for worker in workers:
            worker.close()
