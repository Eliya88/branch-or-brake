"""Figures of the slides and the report, drawn from the analysis JSON files (no numbers typed in).

    python -m bob.analysis.figures [--only pareto levels] [--out runs/figures]

* `overthinking`: share of CoT tokens generated after the answer was already there.
* `pareto`: accuracy and token change against CoT, every frozen method, per benchmark.
* `ladder`: the brake's gate ladder (D2): premature stops and net token saving per rung.
* `levels`: the frozen brake by MATH level, with the baselines' accuracy change.
* `online`: online branching methods against the online brake-only run (H2 view).

Every method is compared with CoT on its own logs: replays with CoT replayed on the same
annotated traces, online runs and Majority@N with the CoT mean over all logged samples. The
two CoT references differ by up to a point, so the figures plot differences, never raw accuracies.
Error bars are the 95% problem-clustered bootstrap intervals stored in the reports.

Writes `<name>.pdf` (report) and `<name>.png` (slides, 300 dpi) to `<BOB_RUNS_DIR>/figures`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from bob.orchestration import runinfo
from bob.orchestration.generate import DEFAULT_TAG, run_root
from bob.orchestration.registry import load_registry_entry

GEN_RUNS = {"math500": "p2-math500-gen", "aime": "p2-aime-gen"}
H2_RUN = "p5-aime-s1"  # holds the pooled report over all five P5 runs
TITLES = {"math500": "MATH-500", "aime": "AIME 2024–25"}
LADDER = (
    ("ladder/k2", "2 agreeing probes"),
    ("ladder/k3", "3 agreeing probes"),
    ("ladder/k2+conf", "2 agreeing + confidence"),
    ("ladder/k2+conf+tc", "2 agreeing + confidence\n+ </think> (frozen)"),
)
REPLAYED = (("ours", "Brake (ours)"), ("deer", "DEER"), ("dynasor", "Dynasor"), ("eat", "EAT"))
MATH_LEVELS = ("L1", "L2", "L3", "L4", "L5")

# Reference palette, light surface. In the method charts blue is our brake, orange is
# Branch-or-Brake, and baselines are gray, told apart by marker and label.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, BASE = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
MARKERS = {
    "ours": "o",
    "brake": "o",
    "bob": "o",
    "eager": "X",
    "deer": "s",
    "dynasor": "^",
    "eat": "D",
    "maj2": "P",
}


def load(run_id: str, name: str, tag: str) -> dict[str, Any]:
    path = run_root(load_registry_entry(run_id), tag) / "analysis" / name
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run the analysis that writes it first.")
    return json.loads(path.read_text(encoding="utf-8"))


def delta(c: dict[str, Any]) -> dict[str, float]:
    """One paired comparison in plot units: percentage points and percent."""
    lo, hi = c["d_accuracy_ci95"]
    tlo, thi = c["d_tokens_rel_ci95"]
    return {
        "acc": 100 * c["d_accuracy"],
        "acc_lo": 100 * lo,
        "acc_hi": 100 * hi,
        "tok": 100 * c["d_tokens_rel"],
        "tok_lo": 100 * tlo,
        "tok_hi": 100 * thi,
    }


def frozen_configs(p4: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The frozen configuration of each replayed method."""
    out = {c["method"]: c for c in p4["configs"] if c["frozen"]}
    missing = [m for m, _ in REPLAYED if m not in out]
    if missing:
        raise ValueError(f"no frozen configuration for {missing}")
    return out


def pareto_rows(p4: dict[str, Any], h2: dict[str, Any], benchmark: str) -> list[dict[str, Any]]:
    """Every point of one Pareto panel, with its own CoT reference."""
    frozen = frozen_configs(p4)
    rows = [
        {"key": m, "label": label, "online": False, **delta(frozen[m]["vs_cot"]["all"])}
        for m, label in REPLAYED
    ]
    n2 = p4["majority_at_n"]["2"]["vs_cot_all_samples"]["all"]
    rows.append({"key": "maj2", "label": "Majority@2", "online": False, **delta(n2)})
    test = h2["tests"][benchmark]["vs_cot"]
    n = h2["n_problems"][benchmark]
    for m, label in (
        ("brake", "Brake, online"),
        ("bob", "Branch-or-Brake"),
        ("eager", "EAGer-style"),
    ):
        # The online brake covers only levels 4-5 of MATH-500, which is not this panel's set.
        if test[m]["n_problems"] == n:
            rows.append({"key": m, "label": label, "online": True, **delta(test[m])})
    return rows


def ladder_rows(gates: dict[str, Any]) -> list[dict[str, float]]:
    out = []
    for key, label in LADDER:
        g = gates["configs"][key]["all"]
        out.append(
            {
                "label": label,
                "premature": 100 * g["false_brake_rate"]["value"],
                "saving": 100 * g["net_saving"]["value"],
            }
        )
    return out


def level_rows(p4: dict[str, Any]) -> dict[str, list[dict[str, float]]]:
    frozen = frozen_configs(p4)
    return {m: [delta(frozen[m]["vs_cot"][lv]) for lv in MATH_LEVELS] for m, _ in REPLAYED}


def online_rows(h2: dict[str, Any]) -> list[dict[str, Any]]:
    """Branch-or-Brake and EAGer-style minus brake-only, on the problems all of them ran."""
    groups = (("math500", "MATH-500 L4–5"), ("aime", "AIME, 3 seeds"), ("pooled", "Pooled"))
    out = []
    for g, label in groups:
        for m, name in (("bob", "Branch-or-Brake"), ("eager", "EAGer-style")):
            c = h2["tests"][g][f"{m}-brake"]
            out.append(
                {
                    "group": f"{label}\n({c['n_problems']} problems)",
                    "method": m,
                    "name": name,
                    **delta(c),
                }
            )
    return out


def overthinking_rows(reports: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The `late` bound of both definitions, the one that counts the fewest tokens."""
    out = []
    for b, r in reports.items():
        stats = r["groups"]["all"]["stats"]
        for key, label in (
            ("first", "After the first correct probe"),
            ("settled", "After the answer settled"),
        ):
            s = stats[f"{key}/late/overthinking_share"]
            out.append(
                {
                    "benchmark": b,
                    "key": key,
                    "label": label,
                    "share": 100 * s["value"],
                    "lo": 100 * s["ci"][0],
                    "hi": 100 * s["ci"][1],
                }
            )
    return out


# Drawing. matplotlib is imported here so the row builders stay importable without it.


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9,  # the smallest size AAAI allows, figures are drawn at print size
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "pdf.fonttype": 42,  # AAAI refuses Type 3 fonts
            "ps.fonttype": 42,
        }
    )
    return plt


def _signed(v: float, _pos: int | None = None) -> str:
    r = round(v)
    return "0" if r == 0 else f"{r:+d}".replace("-", "−")


def _zero(ax, axis: str) -> None:
    (ax.axvline if axis == "x" else ax.axhline)(0, color=MUTED, lw=0.9, zorder=1)


def draw_pareto(data: dict[str, list[dict[str, Any]]]):
    plt = _plt()
    from matplotlib.ticker import MaxNLocator

    # Label offsets in points, set by hand after looking at the render.
    place = {
        "math500": {
            "ours": (-7, -3, "right"),
            "deer": (-7, -3, "right"),
            "dynasor": (-11, -38, "center"),
            "eat": (7, -3, "left"),
            "maj2": (0, 13, "center"),
            "bob": (-8, -3, "right"),
            "eager": (8, -13, "left"),
        },
        "aime": {
            "ours": (7, -4, "left"),
            "deer": (-7, -3, "right"),
            "dynasor": (7, -3, "left"),
            "eat": (-7, -3, "right"),
            "maj2": (0, 13, "center"),
            "brake": (7, 2, "left"),
            "bob": (-8, -17, "center"),
            "eager": (-8, 12, "center"),
        },
    }
    # No free space next to this point, so a thin line joins it to its label.
    leader = {("math500", "dynasor")}
    left_room = {"math500": 0.42, "aime": 0.18}  # for the labels left of the points
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), layout="constrained")
    for ax, (b, rows) in zip(axes, data.items(), strict=True):
        for r in rows:
            color = {"ours": BLUE, "brake": BLUE, "bob": ORANGE}.get(r["key"], BASE)
            ax.vlines(r["tok"], r["acc_lo"], r["acc_hi"], color=color, lw=1, alpha=0.45, zorder=2)
            ax.plot(
                r["tok"],
                r["acc"],
                MARKERS[r["key"]],
                ms=7,
                mfc="white" if r["online"] else color,
                mec=color if r["online"] else "white",
                mew=1.6 if r["online"] else 1,
                zorder=3,
            )
            dx, dy, ha = place[b][r["key"]]
            ax.annotate(
                r["label"],
                (r["tok"], r["acc"]),
                (dx, dy),
                textcoords="offset points",
                ha=ha,
                zorder=4,
                bbox={"fc": "white", "ec": "none", "pad": 0.4, "alpha": 0.8},
                arrowprops={
                    "arrowstyle": "-",
                    "color": MUTED,
                    "lw": 0.7,
                    "shrinkA": 0,
                    "shrinkB": 4,
                }
                if (b, r["key"]) in leader
                else None,
            )
        _zero(ax, "x")
        _zero(ax, "y")
        ax.grid(True)
        ax.xaxis.set_major_formatter(_signed)
        ax.yaxis.set_major_formatter(_signed)
        # Whole steps only, because the labels are rounded.
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10], integer=True))
        ax.set_title(TITLES[b])
        ax.set_xlabel("Change in generated tokens vs CoT (%)")
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - left_room[b] * (hi - lo), hi + 0.12 * (hi - lo))
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.1 * (hi - lo), hi)
    axes[0].set_ylabel("Change in accuracy vs CoT (pp)")
    dot = {"marker": "o", "ls": "", "ms": 6, "color": MUTED}
    handles = [
        plt.Line2D([], [], label="Replayed on CoT logs", mec="white", **dot),
        plt.Line2D([], [], label="Online run", mfc="white", mew=1.6, **dot),
    ]
    fig.legend(handles=handles, loc="outside upper right", ncols=2)
    return fig


def _hbars(ax, labels, values, color, fmt) -> None:
    y = range(len(values))
    ax.barh(y, values, height=0.5, color=color)
    for i, v in zip(y, values, strict=True):
        ax.annotate(fmt.format(v), (v, i), (3, 0), textcoords="offset points", va="center")
    ax.set_yticks(y, labels, color=INK)
    ax.set_ylim(len(values) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.grid(True, axis="x")
    ax.spines["left"].set_color(MUTED)


def draw_ladder(data: dict[str, list[dict[str, float]]]):
    plt = _plt()
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.0), sharey=True, layout="constrained")
    for i, (b, rows) in enumerate(data.items()):
        labels = [r["label"] for r in rows]
        _hbars(axes[2 * i], labels, [r["premature"] for r in rows], AQUA, "{:.1f}")
        _hbars(axes[2 * i + 1], labels, [r["saving"] for r in rows], BLUE, "{:.0f}")
        axes[2 * i].set_title(TITLES[b])
        axes[2 * i].set_xlabel("Premature stops\n(% of traces)")
        axes[2 * i + 1].set_xlabel("Tokens saved\n(net, %)")
    return fig


def draw_levels(data: dict[str, list[dict[str, float]]]):
    plt = _plt()
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.0, 2.7), width_ratios=(1, 1.7), layout="constrained"
    )
    x = range(len(MATH_LEVELS))
    names = [lv[1:] for lv in MATH_LEVELS]
    ours = data["ours"]
    saved = [-r["tok"] for r in ours]
    left.bar(x, saved, width=0.5, color=BLUE)
    err = [
        [s + r["tok_hi"] for s, r in zip(saved, ours, strict=True)],
        [-r["tok_lo"] - s for s, r in zip(saved, ours, strict=True)],
    ]
    left.errorbar(x, saved, yerr=err, fmt="none", ecolor=INK, elinewidth=0.9)
    for i, (s, r) in enumerate(zip(saved, ours, strict=True)):
        left.annotate(
            f"{s:.0f}",
            (i, -r["tok_lo"]),
            (0, 2),
            textcoords="offset points",
            ha="center",
        )
    left.set_xticks(x, names)
    left.set_xlabel("MATH level")
    left.set_ylim(0, 80)
    left.grid(True, axis="y")
    left.set_title("Tokens saved by our brake (%)")

    for j, (m, label) in enumerate(REPLAYED):
        off = (j - 1.5) * 0.17
        for i, r in enumerate(data[m]):
            color = BLUE if m == "ours" else BASE
            right.vlines(i + off, r["acc_lo"], r["acc_hi"], color=color, lw=1.1, alpha=0.6)
            right.plot(
                i + off,
                r["acc"],
                MARKERS[m],
                ms=6,
                color=color,
                mec="white",
                mew=0.8,
                label=label if i == 0 else None,
            )
    _zero(right, "y")
    right.set_xticks(x, names)
    right.set_xlabel("MATH level")
    right.yaxis.set_major_formatter(_signed)
    right.grid(True, axis="y")
    right.set_title("Change in accuracy vs CoT (pp)")
    right.legend(loc="lower left", ncols=2, handletextpad=0.2)
    return fig


def draw_online(rows: list[dict[str, Any]]):
    plt = _plt()
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True, layout="constrained")
    groups = list(dict.fromkeys(r["group"] for r in rows))
    style = {"bob": (ORANGE, "o", -0.18), "eager": (BASE, MARKERS["eager"], 0.22)}
    for ax, k in zip(axes, ("acc", "tok"), strict=True):
        for r in rows:
            color, marker, off = style[r["method"]]
            y = groups.index(r["group"]) + off
            ax.hlines(y, r[f"{k}_lo"], r[f"{k}_hi"], color=color, lw=1.6)
            ax.plot(r[k], y, marker, ms=7, color=color, mec="white", mew=1)
            ax.annotate(
                f"{r[k]:+.1f}".replace("-", "−") if k == "acc" else _signed(r[k]),
                (r[k], y),
                (0, 6),
                textcoords="offset points",
                ha="center",
                bbox={"fc": "white", "ec": "none", "pad": 0.3},
            )
        _zero(ax, "x")
        ax.grid(True, axis="x")
        ax.xaxis.set_major_formatter(_signed)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        ax.margins(x=0.05)
    axes[0].set_yticks(range(len(groups)), groups, color=INK)
    axes[0].set_ylim(len(groups) - 0.5, -0.5)
    axes[0].set_title("Accuracy vs brake only (pp)")
    axes[1].set_title("Generated tokens vs brake only (%)")
    names = {r["method"]: r["name"] for r in rows}
    handles = [
        plt.Line2D([], [], marker=style[m][1], color=style[m][0], ms=6, mec="white", label=n)
        for m, n in names.items()
    ]
    fig.legend(handles=handles, loc="outside upper right", ncols=2)
    return fig


def draw_overthinking(rows: list[dict[str, Any]]):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.3, 2.2), layout="constrained")
    benches = list(dict.fromkeys(r["benchmark"] for r in rows))
    style = {"first": (BLUE, -0.19), "settled": (AQUA, 0.19)}
    for r in rows:
        color, off = style[r["key"]]
        x = benches.index(r["benchmark"]) + off
        first = benches.index(r["benchmark"]) == 0
        ax.bar(x, r["share"], width=0.35, color=color, label=r["label"] if first else None)
        ax.vlines(x, r["lo"], r["hi"], color=INK, lw=0.9)
        ax.annotate(
            f"{r['share']:.0f}%",
            (x, r["hi"]),
            (0, 2),
            textcoords="offset points",
            ha="center",
        )
    ax.set_xticks(range(len(benches)), [TITLES[b] for b in benches], color=INK)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(-0.6, len(benches) - 0.4)
    ax.grid(True, axis="y")
    ax.set_title("Share of CoT tokens (%)")
    ax.legend(loc="upper right", handlelength=1, handleheight=1)
    return fig


def build(name: str, tag: str):
    """The figure `name` from the reports on disk."""
    p4 = {b: load(r, "p4_replay.json", tag) for b, r in GEN_RUNS.items()}
    if name == "overthinking":
        reports = {b: load(r, "overthinking.json", tag) for b, r in GEN_RUNS.items()}
        return draw_overthinking(overthinking_rows(reports))
    if name == "pareto":
        h2 = load(H2_RUN, "h2_pooled.json", tag)
        return draw_pareto({b: pareto_rows(p4[b], h2, b) for b in GEN_RUNS})
    if name == "ladder":
        return draw_ladder(
            {b: ladder_rows(load(r, "review_gates.json", tag)) for b, r in GEN_RUNS.items()}
        )
    if name == "levels":
        return draw_levels(level_rows(p4["math500"]))
    if name == "online":
        return draw_online(online_rows(load(H2_RUN, "h2_pooled.json", tag)))
    raise ValueError(f"figure must be one of {FIGURES}")


FIGURES = ("overthinking", "pareto", "ladder", "levels", "online")


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    # No creation date, so an unchanged figure gives an identical file.
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(out / f"{name}.png", dpi=300)


def main(argv: Sequence[str] | None = None, builder: Callable = build) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", choices=FIGURES, default=list(FIGURES))
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--out", type=Path, help="default: <BOB_RUNS_DIR>/figures")
    args = ap.parse_args(argv)
    out = args.out or runinfo.runs_root() / "figures"
    for name in args.only:
        save(builder(name, args.tag), out, name)
        print(out / f"{name}.pdf")


if __name__ == "__main__":
    main()
