"""Recompute both runs from relative step times. No model, network or GPU required."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def close(value, expected):
    np.testing.assert_allclose(value, float(expected), rtol=1e-10, atol=1e-10)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(series):
    folder = DATA / series
    obs = read(folder / "observations.csv")
    samples = read(folder / "steps.csv")
    schedule = read(DATA / "inputs/schedule.csv")
    suffix = "-cold" if series == "cold" else ""
    check(len(schedule) == 192 and len(obs) == len(samples) == 204, "series length")
    check(len({row["run_id"] for row in obs}) == 204, "duplicate run")
    groups, hashes, transfers = {}, {}, {}
    for i, (row, sample) in enumerate(zip(obs, samples)):
        key, p, arm = (row[k] for k in ("run_id", "prompt_id", "arm"))
        check(sample["run_id"] == key, key)
        if i < 192:
            plan = schedule[i]
            check((key, p, arm) == (plan["run_id"] + suffix, plan["prompt_id"], plan["arm"]), key)
        else:
            check(arm == "R" and key == "r1" + p, key)
        ns = np.array([int(sample[f"step_{j}_ns"]) for j in range(33, 161)])
        check(ns.min() > 0 and ns.sum() == int(row["elapsed_ns"]), key)
        times = ns / 1e6
        close(times.mean(), row["t_ms"])
        close(np.quantile(times, .95, method="inverted_cdf"), row["p95_ms"])
        groups.setdefault((p, arm), []).append(times)
        hashes.setdefault(p, set()).add(row["logits_sha"])
        if arm in "BCD":
            check(int(row["hit"]) + int(row["miss"]) == 16384, key)
            check(int(row["counts"]) == 2560 and int(row["diff"]) == 0, key)
            transfers.setdefault(p, set()).add((int(row["miss"]), int(row["h2d"]) + int(row["early"])))
        if arm == "D":
            check(int(row["attempt"]) + int(row["no_miss"]) == 1920, key)
            check(row["attempt"] == row["consumed"] == row["ready"], key)
            check(row["early"] == row["d2d"], key)
    check(len(hashes) == 12 and all(len(s) == 1 for s in hashes.values()), "output digests")
    check(all(len(s) == 1 for s in transfers.values()), "traffic mismatch")
    paired = read(folder / "paired.csv")
    check([x["prompt"] for x in paired] == sorted(hashes), "prompt order")
    means, tails = {}, {}
    for arm in "ABCDR":
        times = [np.array(groups[row["prompt"], arm]) for row in paired]
        check(all(len(x) == (1 if arm == "R" else 4) for x in times), "run count")
        means[arm] = np.array([np.median(x.mean(axis=1)) for x in times])
        tails[arm] = np.array([np.quantile(x, .95, method="inverted_cdf") for x in times])
        for row, t, tail in zip(paired, means[arm], tails[arm]):
            close(t, row[arm])
            close(tail, row[arm + "_p95"])
    for row in read(folder / "summary.csv"):
        arm = row["arm"]
        close(means[arm].mean(), row["mean_median_ms"])
        close(tails[arm].mean(), row["mean_p95"])
    idx = np.random.default_rng(20261223).integers(0, 12, (10000, 12))
    print(series)
    for row in read(folder / "effects.csv"):
        test, base = row["test"], row["base"]
        g = 100 * (1 - means[test] / means[base])
        tail = 100 * (tails[test] / tails[base] - 1)
        close((g > 0).sum(), row["wins"])
        for x, name, lo, hi in [(g, "gain_pct", "ci_low", "ci_high"),
                                 (tail, "p95_growth", "p95_lo", "p95_hi")]:
            bounds = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
            close(x.mean(), row[name])
            close(bounds[0], row[lo])
            close(bounds[1], row[hi])
        print(f"  {test}/{base}  time reduction {g.mean():+.3f}%  p95 growth {tail.mean():+.3f}%")
    balance = json.loads((folder / "balance.json").read_text())
    for name, field in [("attempts", "attempt"), ("ready", "ready"), ("used", "consumed"),
                        ("no_miss", "no_miss"), ("all_misses", "miss"),
                        ("early_bytes", "early"), ("d2d_bytes", "d2d")]:
        check(sum(int(x[field]) for x in obs if x["arm"] == "D") == balance[name], name)
    print(f"  {balance['used']} timely copies used")
    return hashes


if __name__ == "__main__":
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name)
    check(verify("cold") == verify("prefilled"), "series differ in final output hashes")
    print("Both series verified.")
