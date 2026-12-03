"""Choose the confidence threshold the robot will use, and see what a day-chosen threshold does at night.

    python tools/calibrate.py runs/base_s0
    python tools/calibrate.py runs/base_s0 --rule recall --target 0.8

Reads runs/<run>/eval_val.json (from tools/evaluate.py) and uses the precision / recall curves against the
confidence threshold, averaged over classes, on VAL (never test).
Rules:
  f1      threshold with the best F1 (default)
  recall  highest threshold that still reaches --target recall (a safety robot must not miss people)
Prints both thresholds (chosen on day, chosen on night) and what each gives on night.
Writes runs/<run>/threshold.json and runs/<run>/threshold.png.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common import read_json, write_json


MIN_CONF = 0.05  # below this the curves are dominated by near-zero-score boxes; no robot runs there


def pick(c: dict, rule: str, target: float) -> tuple[int, bool]:
    """Index of the chosen threshold, and whether the rule was met."""
    conf, p, r = np.array(c["conf"]), np.array(c["precision"]), np.array(c["recall"])
    valid = conf >= MIN_CONF
    if rule == "recall":
        ok = np.where((r >= target) & valid)[0]
        if len(ok):
            return int(ok.max()), True
        return int(np.where(valid)[0][0]), False  # lowest allowed threshold = the most recall we can get
    f1 = np.where(valid, 2 * p * r / (p + r + 1e-16), -1)
    return int(np.argmax(f1)), True


def at(c: dict, i: int) -> dict:
    return {"conf": c["conf"][i], "precision": c["precision"][i], "recall": c["recall"][i]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--rule", default="f1", choices=["f1", "recall"])
    ap.add_argument("--target", type=float, default=0.8)
    a = ap.parse_args()
    run = Path(a.run)
    e = read_json(run / "eval_val.json")
    if "night" not in e:
        raise SystemExit("eval_val.json has no night results: run tools/make_night.py then tools/evaluate.py")
    dc, nc = e["day"]["curves"], e["night"]["curves"]
    (i_day, ok_day), (i_night, ok_night) = pick(dc, a.rule, a.target), pick(nc, a.rule, a.target)
    res = {"rule": a.rule, "target": a.target if a.rule == "recall" else None,
           "chosen_on_day": {"threshold": dc["conf"][i_day], "day": at(dc, i_day), "night": at(nc, i_day)},
           "chosen_on_night": {"threshold": nc["conf"][i_night], "night": at(nc, i_night)},
           "target_met": {"day": ok_day, "night": ok_night}}
    write_json(res, run / "threshold.json")
    cd, cn = res["chosen_on_day"], res["chosen_on_night"]
    print(f"rule {a.rule}{' >= ' + str(a.target) if a.rule == 'recall' else ''}")
    print(f"threshold chosen on DAY   = {cd['threshold']:.2f}: day P {cd['day']['precision']:.2f} R {cd['day']['recall']:.2f}"
          f"  | at NIGHT P {cd['night']['precision']:.2f} R {cd['night']['recall']:.2f}")
    print(f"threshold chosen on NIGHT = {cn['threshold']:.2f}: night P {cn['night']['precision']:.2f} R {cn['night']['recall']:.2f}")
    for name, ok in (("day", ok_day), ("night", ok_night)):
        if not ok:
            print(f"WARNING: recall >= {a.target} is not reachable on {name} val at any threshold >= {MIN_CONF}; "
                  f"used the lowest allowed threshold. Lower --target or improve the model; say so in REPORT.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
        for c, name, col in ((dc, "day", "#2b6cb0"), (nc, "night", "#c05621")):
            ax.plot(c["conf"], c["recall"], color=col, lw=2.2, label=f"{name} recall")
            ax.plot(c["conf"], c["precision"], color=col, lw=1.6, ls="--", label=f"{name} precision")
        ax.axvline(cd["threshold"], color="#2b6cb0", lw=1, ls=":")
        ax.axvline(cn["threshold"], color="#c05621", lw=1, ls=":")
        ax.annotate("chosen on day", (cd["threshold"], 0.04), color="#2b6cb0", fontsize=8, ha="left")
        ax.annotate("chosen on night", (cn["threshold"], 0.12), color="#c05621", fontsize=8, ha="left")
        ax.set_xlabel("confidence threshold")
        ax.set_ylim(0, 1.02)
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, ncol=2, loc="upper right")
        ax.set_title(f"{run.name}: one threshold, two worlds (val)", fontsize=10)
        fig.tight_layout()
        fig.savefig(run / "threshold.png")
        print("plot:", run / "threshold.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
