"""Compare runs layer by layer: per-layer MoE time and its cumulative sum, as line plots.

The input is a group directory. Each direct subdirectory holding rank*.jsonl timing files is one
run, and its name is the run's legend label. Symlinks work, so existing runs can be grouped without
copying:

  results/A/
    stock/           -> ../e2e2-stock        (rank*.jsonl)
    thresh 0 MiB/    -> ../e2e2-thresh0
    thresh 64 MiB/   -> ../e2e2-thresh64m

Runs are drawn in alphabetical order of their names, which also fixes their colours. For each
requested step, two PNGs:

  <prefix>-step<S>-layers.png      per layer: the slowest rank's layer makespan (log y)
  <prefix>-step<S>-cumulative.png  the same values summed over layers

Layer makespan is analyse_moe_timing.row_metrics()["makespan"] (route start to post end, on the
rank's own clock); the slowest rank stands for the layer, as in analyse_moe_timing.py. MoE layers
only, not wall clock.

Usage (from <MEGATRON_ROOT>, venv active):
  python deliverance/scripts/plot_moe_layer_lines.py results/A --step 0
  python deliverance/scripts/plot_moe_layer_lines.py results/A --step 0 9 -o local/plots --prefix A
"""

import argparse
import collections
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyse_moe_timing import row_metrics  # noqa: E402

# Categorical colours, validated so that every pair stays distinguishable (lines can cross):
# blue, aqua, yellow, green, red. Hence at most 5 runs per figure.
COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#e34948"]
SURFACE = "#fcfcfb"
TEXT, TEXT_2 = "#0b0b0b", "#52514e"
GRID = "#e4e3df"


def find_runs(group_dir):
    """(name, path) of every subdirectory with rank*.jsonl, sorted by name."""
    runs = []
    for entry in sorted(os.scandir(group_dir), key=lambda e: e.name):
        if not entry.is_dir():  # follows symlinks
            continue
        if glob.glob(os.path.join(entry.path, "rank*.jsonl")):
            runs.append((entry.name, entry.path))
        else:
            print(f"warning: skipping {entry.path}: no rank*.jsonl", file=sys.stderr)
    return runs


def layer_times(run_dir):
    """{step: {layer: slowest rank's makespan in ms}} and the number of rank files."""
    files = sorted(glob.glob(os.path.join(run_dir, "rank*.jsonl")))
    times = collections.defaultdict(lambda: collections.defaultdict(float))
    for path in files:
        with open(path) as fh:
            for line in fh:
                row = json.loads(line)
                ms = row_metrics(row)["makespan"] / 1e3
                layer = times[row["step"]]
                layer[row["layer"]] = max(layer[row["layer"]], ms)
    return times, len(files)


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_2, labelsize=9)


def end_labels(ax, ends, log, decimals):
    """Label each line at its last point, pushed apart so labels never overlap."""
    lo, hi = ax.get_ylim()
    placed = []
    for y, label, x in sorted(ends):
        if placed:
            # Log axis: >= 18% apart; linear axis: >= 4.5% of the axis range apart.
            floor = placed[-1] * 1.18 if log else placed[-1] + 0.045 * (hi - lo)
            ty = max(y, floor)
        else:
            ty = y
        placed.append(ty)
        ax.annotate(f"{label}: {y:.{decimals}f} ms", (x, y), xytext=(x + 0.4, ty),
                    textcoords="data", va="center", fontsize=9, color=TEXT)


def plot(series, step, title, subtitle, ylabel, log, out_path):
    """series: [(label, layers, values)] in colour order."""
    fig, ax = plt.subplots(figsize=(13, 6), facecolor=SURFACE)
    style(ax)
    for i, (label, layers, values) in enumerate(series):
        ax.plot(layers, values, color=COLORS[i], linewidth=2.2, marker="o", markersize=4,
                label=label)
    if log:
        ax.set_yscale("log")
    last = max(layers[-1] for _, layers, _ in series)
    ax.set_xticks(range(1, last + 1))
    ax.set_xlim(0.5, last + 5)
    ax.set_xlabel("MoE layer", color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    # Per-layer values (log) get 1 decimal; cumulative sums whole ms. The legend goes where the
    # lines are not: top right above the flat per-layer lines, top left above the rising sums.
    end_labels(ax, [(values[-1], label, layers[-1]) for label, layers, values in series], log,
               1 if log else 0)
    ax.legend(loc="upper right" if log else "upper left", ncol=min(len(series), 3),
              frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.text(0.01, 0.915, subtitle, fontsize=9, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(out_path)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("group_dir", help="directory whose subdirectories are the runs to compare")
    parser.add_argument("--step", type=int, nargs="+", required=True)
    parser.add_argument("-o", "--out-dir", help="output directory (default: the group directory)")
    parser.add_argument(
        "--prefix", help="output file name prefix (default: the group directory's name)"
    )
    args = parser.parse_args()

    group_dir = args.group_dir.rstrip("/")
    runs = find_runs(group_dir)
    if not runs:
        sys.exit(f"no subdirectory of {group_dir} holds rank*.jsonl")
    if len(runs) > len(COLORS):
        sys.exit(f"{len(runs)} runs in {group_dir}; at most {len(COLORS)} fit one figure "
                 "with distinguishable colours")
    out_dir = args.out_dir or group_dir
    prefix = args.prefix or os.path.basename(os.path.abspath(group_dir))
    os.makedirs(out_dir, exist_ok=True)

    loaded = []
    for name, path in runs:
        times, n_ranks = layer_times(path)
        loaded.append((name, times, n_ranks))
    if len({n for _, _, n in loaded}) > 1:
        print("warning: runs have different rank counts: "
              + ", ".join(f"{name}={n}" for name, _, n in loaded), file=sys.stderr)

    for step in args.step:
        missing = [name for name, times, _ in loaded if step not in times]
        if missing:
            sys.exit(f"step {step} not found in: {', '.join(missing)}")
        if len({tuple(sorted(times[step])) for _, times, _ in loaded}) > 1:
            print(f"warning: step {step}: runs cover different layers", file=sys.stderr)

        per_layer, cumulative = [], []
        for name, times, _ in loaded:
            layers = sorted(times[step])
            values = [times[step][layer] for layer in layers]
            running, total = [], 0.0
            for value in values:
                total += value
                running.append(total)
            per_layer.append((name, layers, values))
            cumulative.append((name, layers, running))

        base = os.path.join(out_dir, f"{prefix}-step{step}")
        what = "the slowest rank's layer time (route to post; MoE only, not wall clock)"
        plot(per_layer, step, f"{prefix}: step {step}, MoE time per layer",
             f"per MoE layer, {what}", "slowest rank's layer time, ms (log)", True,
             f"{base}-layers.png")
        plot(cumulative, step, f"{prefix}: step {step}, cumulative MoE time over layers",
             f"running sum over layers of {what}", "cumulative over layers, ms", False,
             f"{base}-cumulative.png")


if __name__ == "__main__":
    main()
