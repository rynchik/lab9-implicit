"""Замеры ROS1, влияние N и M, сравнение с явной схемой ЛР8."""

import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import numba
import mpi4py
from mpi4py import MPI
from solver import serial, parallel, warmup, initial, parameters

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report"
REPEATS = 3
# Полная сетка, затем изменение только N или только M.
CASES = [(20000, 5000), (10000, 5000), (2000, 5000), (20000, 1000)]


def explicit(n, steps, end, comm=None):
    """Явная схема ЛР8: NumPy, два старых/новых слоя, обмен только ореолами."""
    size, rank = (comm.size, comm.rank) if comm is not None else (1, 0)
    h, dt = parameters(n, steps, end, 10 ** (-1.5), size)
    r = 10 ** (-1.5) * dt / h**2
    if r > 0.5:
        raise ValueError("Не выполнено условие явной диффузионной схемы")
    counts = np.full(size, (n - 1) // size, dtype=np.int32)
    counts[: (n - 1) % size] += 1
    offsets = np.concatenate(([0], np.cumsum(counts[:-1]))).astype(np.int32)
    x = np.linspace(0, 1, n + 1) if rank == 0 else None
    whole = initial(x) if rank == 0 else None
    if rank == 0:
        whole[0], whole[-1] = -1.0, 1.0
    current = np.empty(int(counts[rank]) + 2)
    following = np.empty_like(current)
    if comm is None:
        current[:] = whole
    else:
        comm.Scatterv(
            [whole[1:-1], counts, offsets, MPI.DOUBLE] if rank == 0 else None,
            current[1:-1],
            root=0,
        )
    checkpoints = [0, steps // 4, steps // 2, 3 * steps // 4, steps]
    snapshots = [whole.copy()] if rank == 0 else None
    for step in range(1, steps + 1):
        if comm is not None:
            left, right = rank - 1 if rank else MPI.PROC_NULL, (
                rank + 1 if rank + 1 < size else MPI.PROC_NULL
            )
            comm.Sendrecv(
                current[-2:-1],
                dest=right,
                sendtag=20,
                recvbuf=current[:1],
                source=left,
                recvtag=20,
            )
            comm.Sendrecv(
                current[1:2],
                dest=left,
                sendtag=21,
                recvbuf=current[-1:],
                source=right,
                recvtag=21,
            )
        if rank == 0:
            current[0] = -1.0
        if rank == size - 1:
            current[-1] = 1.0
        y, lft, rgt = current[1:-1], current[:-2], current[2:]
        following[1:-1] = (
            y + r * (rgt - 2 * y + lft) + dt / (2 * h) * y * (rgt - lft) + dt * y**3
        )
        current, following = following, current
        if step % 1000 == 0 or step == steps:
            finite = bool(np.isfinite(current[1:-1]).all())
            if comm is not None:
                finite = comm.allreduce(finite, op=MPI.LAND)
            if not finite:
                raise ValueError("Неконечное решение явной схемы")
        if step in checkpoints[1:]:
            if comm is None:
                whole[1:-1] = current[1:-1]
            else:
                comm.Gatherv(
                    current[1:-1],
                    [whole[1:-1], counts, offsets, MPI.DOUBLE] if rank == 0 else None,
                    root=0,
                )
            if rank == 0:
                snapshots.append(whole.copy())
    if rank == 0:
        return x, np.array(checkpoints) * dt, np.array(snapshots)


def worker(method, n, steps):
    comm = MPI.COMM_WORLD
    warmup()
    solve = parallel if method == "implicit" else explicit
    solve(n, 40, 2.0 * 40 / steps, comm=comm)
    reference = (
        np.load(REPORT / f"{method}-{n}-{steps}.npz")["u"] if comm.rank == 0 else None
    )
    samples, errors = [], []
    for _ in range(REPEATS):
        comm.Barrier()
        start = MPI.Wtime()
        result = solve(n, steps, 2.0, comm=comm)
        elapsed = comm.reduce(MPI.Wtime() - start, op=MPI.MAX, root=0)
        if comm.rank == 0:
            np.testing.assert_allclose(result[2], reference, rtol=1e-8, atol=1e-9)
            samples.append(elapsed)
            errors.append(float(np.max(abs(result[2] - reference))))
    if comm.rank == 0:
        print(
            json.dumps(
                dict(
                    samples_s=samples,
                    mean_s=float(np.mean(samples)),
                    std_s=float(np.std(samples, ddof=1)),
                    max_absolute_error=max(errors),
                )
            )
        )


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
        return
    warmup()
    REPORT.mkdir(exist_ok=True)
    path = REPORT / "raw.json"
    data = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else dict(
            end=2.0,
            eps=10 ** (-1.5),
            alpha=0.5,
            repeats=REPEATS,
            warmup_steps=40,
            python=platform.python_version(),
            numpy=np.__version__,
            numba=numba.__version__,
            mpi4py=mpi4py.__version__,
            mpi=MPI.Get_library_version().strip(),
            platform=platform.platform(),
            logical_cpus=os.cpu_count(),
            thread_limits=1,
            mpi_pin=False,
            rows=[],
        )
    )
    env = os.environ.copy()
    for key in [
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ]:
        env[key] = "1"
    env.update(I_MPI_PIN="0", OMPI_MCA_rmaps_base_oversubscribe="1")
    jobs = [
        ("implicit", n, m, p)
        for n, m in CASES
        for p in ([1, 2, 4, 8, 16] if (n, m) == CASES[0] else [1, 4])
    ]
    jobs += [("implicit", 800, 5000, p) for p in [1, 4]]
    jobs += [("explicit", 800, 100000, p) for p in [1, 4]]
    for method, n, steps, p in jobs:
        if any(
            (r["method"], r["N"], r["steps"], r["processes"]) == (method, n, steps, p)
            for r in data["rows"]
        ):
            continue
        print(f"{method}: N={n}, M={steps}, p={p}", flush=True)
        if p == 1:
            solve = serial if method == "implicit" else explicit
            solve(n, 40, 2.0 * 40 / steps)
            samples = []
            for _ in range(REPEATS):
                start = time.perf_counter()
                x, t, u = solve(n, steps, 2.0)
                samples.append(time.perf_counter() - start)
            np.savez_compressed(REPORT / f"{method}-{n}-{steps}.npz", x=x, t=t, u=u)
            row = dict(
                samples_s=samples,
                mean_s=float(np.mean(samples)),
                std_s=float(np.std(samples, ddof=1)),
                max_absolute_error=0.0,
            )
        else:
            result = subprocess.run(
                [
                    os.environ.get("MPIEXEC", "mpiexec"),
                    "-n",
                    str(p),
                    sys.executable,
                    str(ROOT / "benchmark.py"),
                    "--worker",
                    method,
                    str(n),
                    str(steps),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=3600,
            )
            row = json.loads(result.stdout.strip().splitlines()[-1])
        row.update(method=method, N=n, steps=steps, processes=p)
        data["rows"].append(row)
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    for row in data["rows"]:
        base = next(
            r["mean_s"]
            for r in data["rows"]
            if (r["method"], r["N"], r["steps"], r["processes"])
            == (row["method"], row["N"], row["steps"], 1)
        )
        row["speedup"] = base / row["mean_s"]
        row["efficiency"] = row["speedup"] / row["processes"]
    with (REPORT / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = [
            "method",
            "N",
            "steps",
            "processes",
            "mean_s",
            "std_s",
            "speedup",
            "efficiency",
            "max_absolute_error",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data["rows"])
    plot(data["rows"])


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    result = np.load(REPORT / "implicit-20000-5000.npz")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for t, u in zip(result["t"], result["u"]):
        ax.plot(result["x"], u, label=f"t={t:g}")
    ax.set(
        xlabel="Координата x",
        ylabel="Решение u(x,t)",
        title="Неявная схема ROS1, N=20 000, M=5000",
    )
    ax.grid(alpha=0.3)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(REPORT / "solution.png", dpi=150)
    plt.close(fig)
    chosen = [
        r
        for r in rows
        if r["method"] == "implicit" and (r["N"], r["steps"]) == CASES[0]
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, metric, title in zip(
        axes,
        ["mean_s", "speedup", "efficiency"],
        ["Время, с", "Ускорение Tseq/Tp", "Эффективность S/p"],
    ):
        ax.plot([r["processes"] for r in chosen], [r[metric] for r in chosen], "o-")
        ax.set(xlabel="Число процессов", ylabel=title, xticks=[1, 2, 4, 8, 16])
        ax.grid(alpha=0.3)
    fig.suptitle("ROS1: полный расчёт до T=2, среднее трёх запусков")
    fig.tight_layout()
    fig.savefig(REPORT / "performance.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
