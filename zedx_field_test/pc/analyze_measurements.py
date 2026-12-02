#!/usr/bin/env python3
"""
Turn measurements.csv (from zed_measure.py) into the results table and the
error-vs-range chart for the report.

  python3 analyze_measurements.py measurements.csv            # writes next to the CSV
  python3 analyze_measurements.py measurements.csv --target person --note-contains tiles
"""
import argparse, csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Camera constants (ZED X s/n 44544404, HD1200 calibration). Depth is computed at
# full resolution, so the full-res focal length governs precision.
FX_PX, BASELINE_M = 729.1116, 0.120071
DISPARITY_ERR_PX = 0.25        # assumption, stated on the chart

# Reference palette (dataviz skill, light mode)
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984"
SERIES1 = "#2a78d6"
BAND, ZERO = "#e6e5e0", "#b9b8b2"


def load(path, target, note_sub):
    rows = list(csv.DictReader(open(path)))
    out = []
    for r in rows:
        if r["note"].startswith("INVALID"): continue
        if target and r["target"] != target: continue
        if note_sub and note_sub.lower() not in r["note"].lower(): continue
        out.append(r)
    return out


def table(rows):
    hdr = ("| Ref range (m) | Measured (m) | Error (m) | Error (%) | sd (m) | "
           "Detected | Valid depth | Samples | Ground truth | Note |")
    sep = "|" + "---|" * 10
    lines = [hdr, sep]
    for r in sorted(rows, key=lambda r: float(r["ref_distance_m"])):
        lines.append(
            f"| {float(r['ref_distance_m']):.3f} | {float(r['range_mean_m']):.3f} | "
            f"{float(r['range_error_m']):+.3f} | {float(r.get('range_error_pct') or 0):+.1f} | "
            f"{float(r['range_sd_m']):.3f} | {float(r['detect_rate'])*100:.0f}% | "
            f"{float(r['valid_frac_mean'])*100:.0f}% | {r['samples_mean']} | "
            f"{r.get('ref_method','')} | {r['note']} |")
    return "\n".join(lines)


def fit(ref, err):
    """error = a + b*ref.  a ~ constant datum offset (e.g. lens glass vs optical
    centre); b ~ scale error (calibration). Needs >= 3 distances to mean anything."""
    if len(ref) < 3: return None
    b, a = np.polyfit(ref, err, 1)
    resid = err - (a + b * ref)
    return a, b, float(np.sqrt(np.mean(resid ** 2)))


def chart(rows, out_png, title_suffix="", fit=True):
    ref = np.array([float(r["ref_distance_m"]) for r in rows])
    err = np.array([float(r["range_error_m"]) for r in rows])
    sd  = np.array([float(r["range_sd_m"]) for r in rows])
    o = np.argsort(ref); ref, err, sd = ref[o], err[o] * 100, sd[o] * 100   # cm

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)

    xmax = max(4.0, ref.max() * 1.15)
    xs = np.linspace(0.3, xmax, 200)
    env = xs ** 2 * DISPARITY_ERR_PX / (FX_PX * BASELINE_M) * 100      # cm
    ax.fill_between(xs, -env, env, color=BAND, linewidth=0, zorder=1)
    ax.axhline(0, color=ZERO, linewidth=1, zorder=2)

    # Constant-disparity-bias fit, err = k*Z^2, drawn only over the measured span
    # (no extrapolation on the chart). Needs >= 3 points.
    k = None
    if fit and len(ref) >= 3:
        k = float(np.sum(err * ref ** 2) / np.sum(ref ** 4))            # cm per m^2
        xf = np.linspace(0, ref.max(), 100)
        ax.plot(xf, k * xf ** 2, color=INK2, linewidth=1.3, zorder=3)

    ax.errorbar(ref, err, yerr=sd, fmt="o", color=SERIES1, ecolor=SERIES1,
                elinewidth=2, capsize=0, markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)

    lim = max(np.abs(err).max() + sd.max(), env[np.searchsorted(xs, ref.max())]) * 1.35
    # When every error has one sign, trim the empty side and put the band label there,
    # so it can never sit on a point or whisker. Mixed signs: symmetric, label top-right.
    spare = max(env[-1] * 2.4, 5.0)
    if err.min() >= 0:
        lo, hi, side = -spare, lim, -1          # data above zero, label below
    elif err.max() <= 0:
        lo, hi, side = -lim, spare, +1          # data below zero, label above
    else:
        lo, hi, side = -lim, lim, +1
    ax.set_xlim(0, xmax); ax.set_ylim(lo, hi)

    xa = xmax * 0.965
    ya = float(np.interp(xa, xs, env))
    edge = hi if side > 0 else lo
    ax.annotate(f"stereo precision floor, ±Z²·{DISPARITY_ERR_PX} px / (f·B)",
                xy=(xa, side * ya), xytext=(xmax * 0.99, edge * 0.62),
                ha="right", va="bottom" if side > 0 else "top", color=INK2, fontsize=8.5, zorder=5,
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8,
                                shrinkA=2, shrinkB=0))
    lim = hi   # the fit label below anchors to the top edge
    if k is not None:
        dd = k / 100 * FX_PX * BASELINE_M
        xk = ref.max() * 0.62
        ax.annotate(f"fitted bias: {k:.2f} cm × Z²  (Z in m)\n= a constant {dd:.1f} px disparity bias",
                    xy=(xk, k * xk ** 2), xytext=(0.15, lim * 0.82),
                    ha="left", va="top", color=INK2, fontsize=8.5, zorder=5,
                    arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8,
                                    shrinkA=2, shrinkB=0))
    ax.set_xlabel("Reference range, measured (m)", color=INK2)
    ax.set_ylabel("Range error, measured − reference (cm)", color=INK2)
    fig.text(0.012, 0.975, "Camera-relative range error vs distance" + title_suffix,
             color=INK, fontsize=11.5, fontweight="bold", va="top")
    fig.text(0.012, 0.915, "Points: mean signed error (whiskers ±1 sd across frames)." + (" Line: error ∝ distance² fit." if fit else ""),
             color=MUTED, fontsize=8.5, va="top")

    ax.grid(axis="y", color="#ecebe7", linewidth=0.8, zorder=0)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(ZERO)
    ax.tick_params(colors=INK2, length=0)

    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out_png, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--target", default="person")
    ap.add_argument("--note-contains", default="")
    ap.add_argument("--out-prefix", default=None)
    ap.add_argument("--datum-in", type=float, default=0.0,
                    help="add to every tape reference: how far the tape's start sits in front of the lens glass")
    ap.add_argument("--use-raw", action="store_true",
                    help="use the uncorrected range where the log has one (range_raw_mean_m)")
    ap.add_argument("--fit", action="store_true", help="draw the error-vs-distance-squared fit")
    ap.add_argument("--title-suffix", default="")
    args = ap.parse_args()

    rows = load(args.csv, args.target, args.note_contains)
    if not rows:
        print("no matching rows"); sys.exit(1)
    prefix = args.out_prefix or os.path.splitext(args.csv)[0]
    for r in rows:
        ref = float(r["ref_distance_m"]) + args.datum_in * 0.0254
        meas = float(r["range_raw_mean_m"]) if args.use_raw and r.get("range_raw_mean_m") else float(r["range_mean_m"])
        r["ref_distance_m"], r["range_mean_m"] = f"{ref:.3f}", f"{meas:.3f}"
        r["range_error_m"], r["range_error_pct"] = f"{meas-ref:+.3f}", f"{(meas-ref)/ref*100:+.2f}"

    md = table(rows)
    ref = np.array([float(r["ref_distance_m"]) for r in rows])
    err = np.array([float(r["range_error_m"]) for r in rows])
    f = fit(ref, err)
    summary = [f"rows: {len(rows)}",
               f"mean abs error: {np.mean(np.abs(err)):.3f} m",
               f"worst error: {err[np.argmax(np.abs(err))]:+.3f} m at {ref[np.argmax(np.abs(err))]:.2f} m"]
    if f:
        a, b, rms = f
        summary.append(f"fit error = {a:+.3f} m + {b*100:+.2f}% x range   (residual rms {rms:.3f} m)")
        summary.append("  constant term ~ datum offset (front glass vs optical centre)")
        summary.append("  slope term    ~ scale / calibration error")
    else:
        summary.append("fewer than 3 distances: no offset/scale fit")
    open(prefix + "_table.md", "w").write(md + "\n\n" + "\n".join(summary) + "\n")
    chart(rows, prefix + "_error_vs_range.png", args.title_suffix, fit=args.fit)
    print(md); print(); print("\n".join(summary))
    print(f"\nwrote {prefix}_table.md\n      {prefix}_error_vs_range.png")


if __name__ == "__main__":
    main()
