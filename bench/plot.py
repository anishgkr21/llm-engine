"""The Phase 2 plots (DESIGN.md D28), drawn from a summary.json and nothing else.

  python bench/plot.py bench/results/<run>/summary.json      (PNG files next to it)

  decode_tokens_per_s.png  decode tokens/s against context: the GPU systems; our CPU engine
                           in its own panel (a different scale, not a second axis)
  decode_bandwidth.png     achieved GB/s (from wall time, the base every system has) against
                           context, with the spec peak and the steady-state read ceiling
  ttft.png                 time to first token against prompt length, log-log
  breakdown.png            our per-op breakdown at each breakdown context, stacked by op group

Colors: the dataviz skill's reference categorical palette, assigned to systems in a fixed
order (validated for adjacent pairs on white: no failing check; four slots sit below 3:1
contrast, so every series is also named by a legend and an end label in text ink, and
summary.md is the table view). A system keeps its color in every plot.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"
# Fixed order: a system's slot never depends on which systems a run has.
COLORS = {"ours": "#257de0", "hf": "#f47230", "llamacpp": "#00b894", "llamacpp-fa": "#f2a600", "cpu": "#ee7fac"}
LABELS = {"ours": "ours (GPU)", "ours-control": "ours (GPU), control", "hf": "HF transformers",
          "llamacpp": "llama.cpp F32", "llamacpp-fa": "llama.cpp F32, FA on", "cpu": "ours (CPU)"}
GROUPS = [("attention projections", ("q", "k", "v", "o_proj"), "#257de0"),
          ("MLP projections", ("gate", "up", "down"), "#f47230"),
          ("lm_head", ("lm_head",), "#00b894"),
          ("attention", ("attention",), "#f2a600"),
          ("everything else", None, "#ee7fac")]
DPI = 150


def style(ax, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)


def end_labels(ax, ends: list[tuple[float, float, str]]) -> None:
    """Series names 6 pt right of their last point, in text ink, nudged apart vertically
    (in display space, so it works on linear and log axes alike)."""
    if not ends:
        return
    fig = ax.figure
    fig.canvas.draw()  # the transforms need the final limits
    to_pt = 72.0 / fig.dpi
    min_gap = 11.0  # points between label centres
    pts = sorted(((ax.transData.transform((x, y))[1] * to_pt, x, y, text) for x, y, text in ends))
    placed = []
    for y_pt, x, y, text in pts:
        target = max(y_pt, placed[-1] + min_gap) if placed else y_pt
        placed.append(target)
        ax.annotate(text, (x, y), xytext=(6, target - y_pt), textcoords="offset points", fontsize=7.5, color=TEXT,
                    va="center", ha="left", annotation_clip=False)


def finish(fig, path: Path, source: str) -> None:
    fig.text(0.01, 0.005, source, fontsize=6.5, color=TEXT2, ha="left", va="bottom")
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)


def series(rows: list[dict], key: str, xkey: str, value) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        if r.get("skipped"):
            continue
        v = value(r)
        if v is not None:
            out.setdefault(r[key], []).append((r[xkey], v))
    return {k: sorted(v) for k, v in out.items()}


def line(ax, system: str, pts, ends) -> None:
    base = system.replace("-control", "") if system == "ours-control" else system
    color = COLORS.get(base, TEXT2)
    xs, ys = zip(*pts)
    dashed = system == "ours-control"
    ax.plot(xs, ys, color=color, linewidth=1.5, linestyle=(0, (4, 2)) if dashed else "-", marker="o",
            markersize=4.5 if dashed else 5.5, markerfacecolor=SURFACE if dashed else color, markeredgecolor=color,
            markeredgewidth=1.2, label=LABELS.get(system, system), zorder=3)
    if not dashed:
        ends.append((xs[-1], ys[-1], LABELS.get(system, system)))


def plot_decode_tokens(S: dict, out: Path, source: str) -> Path | None:
    gpu = series(S["decode"], "system", "context", lambda r: r.get("tokens_per_s"))
    cpu = series(S.get("cpu_decode", []), "system", "context", lambda r: r.get("tokens_per_s"))
    if not gpu:
        return None
    fig, axes = plt.subplots(1, 2 if cpu else 1, figsize=(10 if cpu else 7, 4.2),
                             gridspec_kw={"width_ratios": [3, 1]} if cpu else None, squeeze=False)
    ax = axes[0][0]
    style(ax, "context L (cached positions)", "tokens/s (wall time)")
    ends: list = []
    for system, pts in gpu.items():
        line(ax, system, pts, ends)
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, max(x for p in gpu.values() for x, _ in p) * 1.25)
    end_labels(ax, ends)
    ax.legend(fontsize=7.5, frameon=False, labelcolor=TEXT, loc="lower left")
    ax.set_title("Decode on the GPU (Llama 3.2 1B, fp32, one sequence)", fontsize=10, color=TEXT, loc="left")
    if cpu:
        ax2 = axes[0][1]
        style(ax2, "context L", "tokens/s (wall time)")
        for system, pts in cpu.items():
            xs, ys = zip(*pts)
            ax2.bar([str(x) for x in xs], ys, color=COLORS["cpu"], width=0.5, edgecolor=SURFACE, linewidth=1.5)
            for x, y in zip(xs, ys):
                ax2.annotate(f"{y:.3g}", (str(x), y), xytext=(0, 3), textcoords="offset points", ha="center",
                             fontsize=7.5, color=TEXT)
        ax2.set_title("Our CPU engine", fontsize=10, color=TEXT, loc="left")
        ax2.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = out / "decode_tokens_per_s.png"
    finish(fig, path, source)
    return path


def plot_decode_bandwidth(S: dict, out: Path, source: str) -> Path | None:
    gpu = series(S["decode"], "system", "context", lambda r: r.get("achieved_gbs_wall"))
    if not gpu:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    style(ax, "context L (cached positions)", "achieved GB/s (compulsory bytes / wall time)")
    ends: list = []
    for system, pts in gpu.items():
        line(ax, system, pts, ends)
    xmax = max(x for p in gpu.values() for x, _ in p)
    refs = [(S["meta"]["peak_gbs"], "spec peak")]
    if S.get("bandwidth", {}).get("start"):
        refs.append((S["bandwidth"]["start"]["read_gbs"]["median"], "read ceiling (measured)"))
    for y, text in refs:
        ax.axhline(y, color=TEXT2, linewidth=1, linestyle=(0, (2, 2)), zorder=2)
        ax.annotate(f"{text} {y:.0f} GB/s", (0, y), xytext=(4, 3), textcoords="offset points", fontsize=7.5,
                    color=TEXT2)
    ax.set_ylim(0, max(y for y, _ in refs) * 1.1)
    ax.set_xlim(0, xmax * 1.3)
    end_labels(ax, ends)
    ax.legend(fontsize=7.5, frameon=False, labelcolor=TEXT, loc="lower left")
    ax.set_title("Decode: how close each system comes to the memory bandwidth", fontsize=10, color=TEXT, loc="left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = out / "decode_bandwidth.png"
    finish(fig, path, source)
    return path


def plot_ttft(S: dict, out: Path, source: str) -> Path | None:
    rows = S["prefill"] + S.get("cpu_prefill", [])
    pts = series(rows, "system", "length", lambda r: r["ttft_ms"]["median"] if r.get("ttft_ms") else None)
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.set_xscale("log")
    ax.set_yscale("log")
    style(ax, "prompt length T (tokens)", "time to first token (ms, wall)")
    ends: list = []
    for system, p in pts.items():
        line(ax, system, p, ends)
    xs = [x for p in pts.values() for x, _ in p]
    ax.set_xlim(min(xs) / 1.3, max(xs) * 3)
    end_labels(ax, ends)
    ax.legend(fontsize=7.5, frameon=False, labelcolor=TEXT, loc="lower right")
    ax.set_title("Time to first token (log-log)", fontsize=10, color=TEXT, loc="left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = out / "ttft.png"
    finish(fig, path, source)
    return path


def plot_breakdown(S: dict, out: Path, source: str) -> Path | None:
    bds = S.get("breakdown", [])
    if not bds:
        return None
    named = {op for _, ops, _ in GROUPS if ops for op in ops}
    fig, ax = plt.subplots(figsize=(7.5, 1.2 + 0.9 * len(bds)))
    style(ax, "ms per decode step (GPU, event recorder)", "")
    ax.grid(axis="y", visible=False)
    labels = []
    for i, b in enumerate(bds):
        left = 0.0
        for name, ops, color in GROUPS:
            ms = sum(o["median_ms"] for o in b["ops"] if (o["op"] in ops if ops else o["op"] not in named))
            ax.barh(i, ms, left=left, height=0.5, color=color, edgecolor=SURFACE, linewidth=1.5,
                    label=name if i == 0 else None)
            if ms / b["step_gpu_ms"] >= 0.08:
                ax.text(left + ms / 2, i, f"{100 * ms / b['step_gpu_ms']:.0f}%", ha="center", va="center",
                        fontsize=7.5, color=TEXT)
            left += ms
        ax.text(left, i, f"  {b['step_gpu_ms']:.1f} ms", va="center", fontsize=7.5, color=TEXT)
        labels.append(f"L = {b['context']}")
    ax.set_yticks(range(len(bds)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(b["step_gpu_ms"] for b in bds) * 1.15)
    ax.legend(fontsize=7.5, frameon=False, labelcolor=TEXT, ncol=len(GROUPS), loc="lower left",
              bbox_to_anchor=(0, 1.0))
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    path = out / "breakdown.png"
    finish(fig, path, source)
    return path


def plot_all(summary_json: Path) -> list[Path]:
    S = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    out = Path(summary_json).parent
    m = S["meta"]
    gpu = (m.get("gpu") or {}).get("name") or m["device"]["name"]
    source = f"{m['model']} fp32 on {gpu}, commit {m['commit'][:7]}, {m['date']}; bench/plot.py from summary.json"
    made = [plot_decode_tokens(S, out, source), plot_decode_bandwidth(S, out, source), plot_ttft(S, out, source),
            plot_breakdown(S, out, source)]
    return [p for p in made if p]


if __name__ == "__main__":
    for p in plot_all(Path(sys.argv[1])):
        print(p)
