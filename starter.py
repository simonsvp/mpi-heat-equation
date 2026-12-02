"""Variant 4: explicit 2-D heat equation; nearest-neighbor stencil."""
import argparse
import time
import numpy as np

ALPHA = 0.20


def initial_field(mode):
    n = 129 if mode == "test" else 1_025
    axis = np.linspace(0.0, 1.0, n)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    field = np.exp(-110 * ((x - .32) ** 2 + (y - .65) ** 2))
    field += 0.7 * np.exp(-130 * ((x - .72) ** 2 + (y - .25) ** 2))
    # Fixed zero boundary; never updated.
    field[[0, -1], :] = 0
    field[:, [0, -1]] = 0
    return field


def sequential(initial: np.ndarray, steps: int):
    current = np.array(initial, copy=True)
    next_field = np.empty_like(current)
    for _ in range(steps):
        next_field[:] = current  # retain fixed boundary
        next_field[1:-1, 1:-1] = current[1:-1, 1:-1] + ALPHA * (
            current[:-2, 1:-1] + current[2:, 1:-1]
            + current[1:-1, :-2] + current[1:-1, 2:]
            - 4.0 * current[1:-1, 1:-1]
        )
        current, next_field = next_field, current
    return current


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("test", "benchmark"), default="test")
    args = parser.parse_args()
    initial = initial_field(args.mode)
    steps = 15 if args.mode == "test" else 300
    start = time.perf_counter()
    result = sequential(initial, steps)
    elapsed = time.perf_counter() - start
    print(f"mode={args.mode} shape={initial.shape} iterations={steps}")
    print(f"elapsed_s={elapsed:.6f} checksum={result.sum():.9f} min={result.min():.7f} max={result.max():.7f}")
    print(f"boundaries_unchanged={np.array_equal(result[0], initial[0]) and np.array_equal(result[-1], initial[-1])}")


if __name__ == "__main__":
    main()
