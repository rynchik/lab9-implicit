"""Расчёт нелинейной теплопроводности неявной схемой ROS1."""

import argparse
from pathlib import Path
import numpy as np
from mpi4py import MPI
from solver import serial, parallel, warmup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["serial", "parallel"])
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--end", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=Path("solution.npz"))
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    if args.method == "serial" and comm.size != 1:
        parser.error("serial запускается одним процессом")
    warmup()
    comm.Barrier()
    start = MPI.Wtime()
    try:
        result = (
            serial(args.n, args.steps, args.end)
            if args.method == "serial"
            else parallel(args.n, args.steps, args.end, comm=comm)
        )
    except ValueError as exc:
        if comm.rank == 0:
            print(f"Ошибка: {exc}")
        raise SystemExit(1)
    elapsed = comm.reduce(MPI.Wtime() - start, op=MPI.MAX, root=0)
    if comm.rank == 0:
        x, t, u = result
        np.savez_compressed(args.output, x=x, t=t, u=u)
        print(
            f"{args.method}: N={args.n}, M={args.steps}, p={comm.size}, time={elapsed:.6f}s, max|u|={np.max(abs(u[-1])):.6f}"
        )


if __name__ == "__main__":
    main()
