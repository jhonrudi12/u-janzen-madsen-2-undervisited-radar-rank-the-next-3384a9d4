#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Method (fitted on the 2,325 eligible games of the 12 public practice
snapshots, outcomes known):
  * Per eligible game (visits < 25,000, >= 1 nonzero day) build 21
    features: spike-cleaned recent level (median of the last 3
    non-spike days; a day > 4x the game's median day is a spike and is
    dropped), log-linear slopes over the last 7 and 14 days, a
    level-shift slope, favorites share shrunk toward 0.06 with strength
    600 visits, session length, age, last-day momentum, and
    interactions (quality x level, new-launch x quality, spike x slope,
    slope x level). New launches (<= 4 nonzero days) get no slope;
    level + quality carry the signal.
  * Ridge regression (lambda = 1.0) on log 30-day future visits gives a
    predicted log future. Breakout probability is
    Phi((predicted - log(100,000 - visits)) / 0.6026), where 0.6026 is
    the residual spread. Games rank by that probability.
  * List length follows the platform drift D3 (median game's
    last-3-days / first-3-days visit ratio): D3 < 0.86 -> empty list;
    0.86-1.00 -> top 2; 1.00-1.20 -> top 6; >= 1.20 -> top 10.
    Picks need probability >= 0.02.
  * Validated by leave-one-snapshot-out CV: 12/12 pass, mean 0.722.

Stdlib only, deterministic (ties break by game id), no network.
Reads /input/<id>.in (or $INPUT_DIR), writes /output/<id>.out
(or $OUTPUT_DIR) as {"ranked": [...]}.
"""
import json
import math
import os
import statistics
import sys

# Ridge fit on all 12 practice snapshots (lambda = 1.0).
# Feature order:
# logbase s7 s14 rslope favr sess logage spike logspike new logmom k logk
# favr_x_base sess_x_base new_favr new_sess new_logbase k_logbase spike_s7
# s7_x_base
INTERCEPT = 8.008203
SIGMA = 0.6026
MU = [1.987151, 0.008731, 0.006788, 0.006252, 0.054077, 0.46329,
      1.551636, 0.065376, 0.312769, 0.127312, 0.035984, 11.931613,
      1.022023, 0.107309, 0.923372, 0.007067, 0.05668, 0.320981,
      1.616643, 0.004283, 0.020319]
SD = [0.658364, 0.070081, 0.063441, 0.057261, 0.023621, 0.258271,
      0.686942, 0.247189, 0.351085, 0.333322, 0.172527, 4.02776,
      0.270123, 0.062907, 0.623562, 0.019517, 0.174276, 0.855637,
      0.728636, 0.028733, 0.157559]
W = [1.101684, -0.373395, 0.515189, 0.100027, -0.056072, 0.02712,
     -0.088661, -0.011774, -0.219754, -0.046718, 0.301456, -0.009488,
     -0.170962, 0.124358, 0.035623, 0.043848, 0.138382, -0.039478,
     0.346086, 0.029066, 0.197976]

THRESH = 0.02
SPIKE_RATIO = 4.0


def _median(xs):
    return statistics.median(xs) if xs else 0.0


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _logslope(d, idxs):
    pts = [(i, math.log(d[i])) for i in idxs if d[i] > 0]
    if len(pts) < 3:
        return 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    if not den:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def game_features(g):
    """Return the 21 model features, or None if the game has no signal."""
    d = g["daily_visits"]
    nz = [x for x in d if x > 0]
    if not nz:
        return None
    med = _median(nz)
    clean = [i for i, x in enumerate(d)
             if x > 0 and x <= SPIKE_RATIO * med]
    if not clean:
        clean = [i for i, x in enumerate(d) if x > 0]
    k = len(nz)
    if k <= 4:
        base = _median([d[i] for i in clean])
    else:
        base = _median([d[i] for i in clean[-3:]])
    last = d[-1]
    mx = max(d)
    rest = [x for x in d if x > 0 and x < mx] or nz
    med_rest = _median(rest)
    spike_ratio = mx / max(1.0, med_rest)
    spike_recent = 1.0 if (mx > SPIKE_RATIO * med_rest
                           and d.index(mx) >= len(d) - 4) else 0.0
    if k <= 4:
        s7 = s14 = rslope = 0.0
    else:
        s7 = _logslope(d, clean[-7:])
        s14 = _logslope(d, clean)
        first3 = _median([d[i] for i in clean[:3]])
        rslope = (math.log(max(1, base) / max(1, first3)) / 11.0
                  if first3 > 0 else 0.0)
    s7 = _clamp(s7, -0.1, 0.3)
    s14 = _clamp(s14, -0.1, 0.3)
    rslope = _clamp(rslope, -0.1, 0.3)
    favr = (g["favorites"] + 0.06 * 600) / (max(1, g["visits"]) + 600)
    sess = g["avg_session_min"] / 30.0
    lb = math.log10(max(1, base))
    new = 1.0 if k <= 4 else 0.0
    mom = last / max(1.0, base)
    logmom = math.log10(max(0.2, min(5.0, mom)))
    return [
        lb, s7, s14, rslope, favr, sess,
        math.log10(max(1, g["days_since_release"])),
        spike_recent, math.log10(max(1.0, spike_ratio)), new, logmom,
        float(k), math.log10(max(1, k)),
        favr * lb, sess * lb, new * favr, new * sess, new * lb,
        (k / 14.0) * lb, spike_recent * s7, s7 * lb,
    ]


def platform_drift(games):
    """D3: median game's (last-3-days / first-3-days) visit ratio."""
    ratios = []
    for g in games:
        d = g["daily_visits"]
        first = sum(d[:3])
        if first > 50:
            ratios.append(sum(d[-3:]) / first)
    return _median(ratios)


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def rank_snapshot(snap):
    games = snap["games"]
    d3 = platform_drift(games)
    if d3 < 0.86:
        max_picks = 0
    elif d3 < 1.00:
        max_picks = 2
    elif d3 < 1.20:
        max_picks = 6
    else:
        max_picks = 10
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        feats = game_features(g)
        if feats is None:
            continue
        mu_hat = INTERCEPT + sum(
            w * (x - m) / s for w, x, m, s in zip(W, feats, MU, SD))
        need = math.log(max(1.0, 100000 - g["visits"]))
        prob = _phi((mu_hat - need) / SIGMA)
        scored.append((prob, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for prob, gid in scored
            if prob >= THRESH][:max_picks]


def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            snap = json.load(f)
        picks = rank_snapshot(snap)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
