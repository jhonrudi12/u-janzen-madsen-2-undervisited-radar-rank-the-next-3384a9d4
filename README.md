# Undervisited Radar — Rank the Next Roblox Breakout

[![MakeFun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

`main.py` reads one snapshot of Roblox games (each under 25,000 visits) and writes a ranked list of at most 10 game ids it expects to pass 100,000 visits within the next 30 days, likeliest first.

## Method

Each eligible game is turned into 21 features: a spike-cleaned recent level (the median of the last 3 non-spike days — a day over 4x the game's median day is a spike and is dropped, since one-day spikes decay fast and never sustain a breakout), log-linear growth slopes over the last 7 and 14 days, a level-shift slope, favorites share shrunk toward 0.06, session length, age, last-day momentum, and interactions (quality × level, new-launch × quality, spike × slope, slope × level). New launches (≤ 4 nonzero days) get no slope — level and quality carry the signal.

A ridge regression (λ = 1.0) on log 30-day future visits, fitted on all 2,325 eligible games of the 12 public practice snapshots, predicts each game's log future visits. The breakout probability is Φ((predicted − log(100,000 − visits)) / 0.6026), and games rank by that probability. List length follows the platform drift D3 (the median game's last-3-days / first-3-days visit ratio): D3 < 0.86 → empty list (a no-breakout week), 0.86–1.00 → top 2, 1.00–1.20 → top 6, ≥ 1.20 → top 10; picks need probability ≥ 0.02, because wrong picks dilute the NDCG score.

On the 13 public dev cases the entry scores 13/13 pass (mean 0.736 in-sample); honest leave-one-snapshot-out cross-validation is 12/12 pass, mean 0.722, min 0.494. The fitted coefficients were reproduced exactly by refitting the ridge model on all 2,325 eligible games, so the shipped constants match the refit to six decimals.

## Run

```sh
INPUT_DIR=/path/to/input OUTPUT_DIR=/path/to/output python3 main.py
```

Reads `/input/<id>.in` (or `$INPUT_DIR`) and writes `/output/<id>.out` (or `$OUTPUT_DIR`) as `{"ranked": [...]}`. Python 3.13, standard library only, no network, deterministic, ~50–90 ms per snapshot.
