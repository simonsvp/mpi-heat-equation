"""Run independent MPI launches and regenerate CSVs and charts."""
import argparse
import csv
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(command):
    output = subprocess.check_output(command, cwd=ROOT, text=True, timeout=180)
    return output.strip()


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    processes = (1, 2, 4, 8)
    measurements = {"test": [], "benchmark": []}

    def mpi(p, mode):
        record = json.loads(run([args.mpiexec, "-n", str(p), sys.executable,
                                 "parallel.py", "--mode", mode]).splitlines()[-1])
        assert record["processes"] == p and record["mode"] == mode
        assert record["allclose"] and record["boundaries_unchanged"]
        return record

    for p in processes:
        measurements["test"].append(mpi(p, "test"))
        print(f"test p={p}: PASS", flush=True)

    baseline = []
    for repetition in range(3):
        output = run([sys.executable, "starter.py", "--mode", "benchmark"])
        baseline.append(float(re.search(r"elapsed_s=([\d.]+)", output)[1]))
        for p in processes:
            record = mpi(p, "benchmark")
            record["run"] = repetition + 1
            measurements["benchmark"].append(record)
            print(f"benchmark run={repetition + 1} p={p}: {record['elapsed_s']:.6f} s", flush=True)

    baseline_median = statistics.median(baseline)
    summary = [dict(processes="sequential", run1_s=baseline[0], run2_s=baseline[1],
                    run3_s=baseline[2], median_s=baseline_median, speedup=1, efficiency=1)]
    phases = []
    for p in processes:
        group = [row for row in measurements["benchmark"] if row["processes"] == p]
        times = [row["elapsed_s"] for row in group]
        median = statistics.median(times)
        speedup = baseline_median / median
        summary.append(dict(processes=p, run1_s=times[0], run2_s=times[1],
                            run3_s=times[2], median_s=median,
                            speedup=speedup, efficiency=speedup / p))
        phases.append(dict(processes=p,
                           halo_median_s=statistics.median(row["halo_s"] for row in group),
                           update_median_s=statistics.median(row["update_s"] for row in group),
                           median_halo_update_ratio=statistics.median(
                               row["halo_s"] / row["update_s"] for row in group)))

    write_csv(args.output / "results.csv", summary)
    write_csv(args.output / "phases.csv", phases)
    (args.output / "measurements.json").write_text(json.dumps(
        dict(sequential_s=baseline, **measurements), indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for key, title, ylabel, filename in (
        ("median_s", "Execution Time vs MPI Processes", "Median time (s)", "execution-time.png"),
        ("speedup", "Speedup vs MPI Processes", "Speedup (×)", "speedup.png"),
    ):
        fig, ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
        if key == "median_s":
            ax.axhline(baseline_median, color="#667a93", ls="--", label="Sequential median")
            for p, row in zip(processes, summary[1:]):
                ax.scatter([p] * 3, [row[f"run{i}_s"] for i in range(1, 4)],
                           color="#6ecbbb", alpha=0.6, zorder=2)
        else:
            ax.plot(processes, processes, "--", color="#667a93", label="Ideal linear speedup")
        ax.plot(processes, [row[key] for row in summary[1:]], "o-", color="#087f71",
                lw=2.3, ms=7, label="MPI median", zorder=3)
        ax.set(title=title, xlabel="MPI processes", ylabel=ylabel, xticks=processes)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.savefig(args.output / filename, dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
