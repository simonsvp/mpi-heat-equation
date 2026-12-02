"""Row-block MPI solver for the 2-D heat equation."""
import argparse
import json

import numpy as np
from mpi4py import MPI

from starter import ALPHA, initial_field, sequential


def solve(comm, initial, n, steps):
    rank, size = comm.rank, comm.size
    comm.Barrier()
    start = MPI.Wtime()
    base, extra = divmod(n, size)
    rows = [base + (r < extra) for r in range(size)]
    counts = [count * n for count in rows]
    offsets = [0] + list(np.cumsum(counts[:-1], dtype=np.int64))
    owned = rows[rank]
    current = np.zeros((owned + 2, n))
    root_input = [initial, counts, offsets, MPI.DOUBLE] if rank == 0 else None
    comm.Scatterv(root_input, current[1:-1], root=0)
    next_field = current.copy()

    above = rank - 1 if rank else MPI.PROC_NULL
    below = rank + 1 if rank + 1 < size else MPI.PROC_NULL
    first = 2 if rank == 0 else 1
    stop = owned if rank == size - 1 else owned + 1
    halo_s = update_s = 0.0
    for _ in range(steps):
        if size > 1:
            phase_start = MPI.Wtime()
            comm.Sendrecv(current[1], above, 10, current[-1], below, 10)
            comm.Sendrecv(current[-2], below, 11, current[0], above, 11)
            halo_s += MPI.Wtime() - phase_start

        phase_start = MPI.Wtime()
        if first < stop:
            center = current[first:stop, 1:-1]
            next_field[first:stop, 1:-1] = center + ALPHA * (
                current[first - 1:stop - 1, 1:-1]
                + current[first + 1:stop + 1, 1:-1]
                + current[first:stop, :-2]
                + current[first:stop, 2:]
                - 4.0 * center
            )
        current, next_field = next_field, current
        update_s += MPI.Wtime() - phase_start

    result = np.empty((n, n)) if rank == 0 else None
    root_output = [result, counts, offsets, MPI.DOUBLE] if rank == 0 else None
    comm.Gatherv(current[1:-1], root_output, root=0)
    comm.Barrier()
    elapsed = MPI.Wtime() - start

    # Report phase maxima separately and a paired ratio from the slowest rank.
    timings = comm.gather((elapsed, halo_s, update_s), root=0)
    return result, timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("test", "benchmark"), default="test")
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    n, steps = (129, 15) if args.mode == "test" else (1025, 300)
    if comm.size > n:
        parser.error(f"at most {n} ranks are supported")

    initial = initial_field(args.mode) if comm.rank == 0 else None
    result, timings = solve(comm, initial, n, steps)
    passed = None
    if comm.rank == 0:
        reference = sequential(initial, steps)
        whole = bool(np.allclose(result, reference, rtol=1e-6, atol=1e-8, equal_nan=True))
        boundaries = (
            np.array_equal(result[[0, -1], :], initial[[0, -1], :])
            and np.array_equal(result[:, [0, -1]], initial[:, [0, -1]])
        )
        slowest = max(range(comm.size), key=lambda rank: timings[rank][0])
        elapsed, halo, update = timings[slowest]
        print(json.dumps(dict(
            mode=args.mode, processes=comm.size, workers=comm.size,
            shape=[n, n], iterations=steps, elapsed_s=elapsed,
            slowest_rank=slowest, halo_s=halo, update_s=update,
            halo_max_s=max(t[1] for t in timings),
            update_max_s=max(t[2] for t in timings),
            checksum=float(result.sum()), max_abs_error=float(np.max(np.abs(result - reference))),
            allclose=whole, boundaries_unchanged=boundaries,
        )), flush=True)
        passed = whole and boundaries
    if not comm.bcast(passed, root=0):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
