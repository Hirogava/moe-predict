"""Verify the published records offline. Run without -O."""
from pathlib import Path
from collections import defaultdict
import hashlib, csv
import numpy as np
from src.statistics_e0 import calculate

if not __debug__:
    raise RuntimeError("Enable assertions")
data = Path(__file__).resolve().parents[1] / "data"


def read(name):
    with (data/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_table(name, rows):
    expected = read(name)
    assert len(rows) == len(expected)
    for x, y in zip(rows, expected):
        assert x.keys() == y.keys()
        for k, v in x.items():
            if isinstance(v, str):
                assert v == y[k], (name, k)
            else:
                np.testing.assert_allclose(v, float(y[k]), atol=1e-10, rtol=1e-12)


for line in (data/"SHA256SUMS").read_text().splitlines():
    digest, name = line.split()
    assert hashlib.sha256((data/name).read_bytes()).hexdigest() == digest, name
with np.load(data/"traces.npz", allow_pickle=False) as archive:
    traces = dict(archive)


def matrix(row, name, typ, shape):
    key, sha = {"slots": ("slots", "slots"), "ids": ("ids", "route"),
                "decisions": (row["arm"], "decisions")}[name]
    arr = traces[row["prompt_id"]+"_"+key]
    assert arr.shape == shape and arr.dtype == np.dtype(typ)
    assert hashlib.sha256(arr.tobytes()).hexdigest() == row[sha+"_sha"]
    return arr


schedule = read("inputs/schedule.csv")
records = read("observations.csv")
steps = read("steps.csv")
assert len(schedule) == len(records) == len(steps) == 240
assert len({x["run_id"] for x in records}) == 240
arms = "ABDEF"
blocks, groups = defaultdict(dict), defaultdict(list)
ps = sorted({x["prompt_id"] for x in records})
assert len(ps) == 12
for row, plan, step in zip(records, schedule, steps):
    assert all(row[k] == v for k, v in plan.items())
    assert step["run_id"] == row["run_id"]
    ns = np.array([int(step[f"step_{i}_ns"]) for i in range(33, 161)])
    assert ns.min() > 0 and ns.sum() == int(row["elapsed_ns"])
    for k in ("block", "page_faults", "rss"):
        row[k] = int(row[k])
    for k in ("ram_min", "global_gpu_delta_mib", "mean_ms", "p95_ms"):
        row[k] = float(row[k])
    ms = ns / 1e6
    np.testing.assert_allclose([row["mean_ms"], row["p95_ms"]],
                               [ms.mean(), np.quantile(ms, .95, method="inverted_cdf")],
                               rtol=1e-12)
    arm, p = row["arm"], row["prompt_id"]
    assert row["graph"] == str(int(arm == "A")) and int(row["read_bytes"]) == 0
    if arm != "A":
        ids = matrix(row, "ids", "<i4", (160,16,8))
        slots = matrix(row, "slots", "u1", (160,16,8))
        assert ids.min() >= 0 and ids.max() < 64 and slots.max() < 139
        assert (np.diff(np.sort(slots.astype(int), axis=-1), axis=-1) > 0).all()
        assert int(row["hit"]) + int(row["miss"]) == 16384
        assert int(row["bytes_host"]) == int(row["early"]) + int(row["h2d"])
        assert int(row["d2d"]) == (int(row["early"]) if arm in "DE" else 0)
    if arm in "DEF":
        matrix(row, "decisions", "<i4", (160,16,2))
        assert row["ready"] == row["attempt"] == row["consumed"]
        assert sum(int(row[k]) for k in ("attempt", "unsafe", "no_miss")) == 1920
    blocks[row["block"]][arm] = row
    groups[p, arm].append((row, ms))

assert len(blocks) == 48
group = np.array([0,0,1,1,0,1,1,0,1,1,0,1,1,0,0,0])
for b,arms_by_key in blocks.items():
    assert set(arms_by_key)==set(arms)
    assert len({x['logits_sha'] for x in arms_by_key.values()})==1
    assert len({(arms_by_key[k]['slots_sha'],arms_by_key[k]['miss'],arms_by_key[k]['bytes_host']) for k in 'BDEF'})==1
    dest=arms_by_key['F'];original=arms_by_key['D']
    assert dest['decisions_sha']==arms_by_key['E']['decisions_sha']
    slots=matrix(dest,'slots',np.uint8,(160,16,8))
    ids=matrix(dest,'ids','<i4',(160,16,8))
    dr=matrix(original,'decisions','<i4',(160,16,2))
    fr=matrix(dest,'decisions','<i4',(160,16,2))
    assert not dr[:32].any() and not dr[:,15].any()
    expected=dr.copy()
    for i,l in zip(*np.where(dr[:,:,0]>0)):
        expert,slot=dr[i,l]-1
        pos=np.flatnonzero(ids[i,l+1]==expert)
        assert len(pos)==1 and slots[i,l+1,pos[0]]==slot
        if group[l]==group[l+1] and slot in slots[i,l]:expected[i,l]=0
    assert np.array_equal(expected,fr)
    assert int(original['attempt'])-int(dest['attempt'])==int(dest['unsafe'])
    for k,decisions in [('D',dr),('E',fr),('F',fr)]:
        cnt=(decisions[:,:15,0]>0).sum(axis=0)
        assert cnt.sum()==int(arms_by_key[k]['attempt'])
        assert cnt@np.where(group[1:]==0,4079616,3538944)==int(arms_by_key[k]['early'])

calculate(records, groups, ps, arms, check_table)
validation = read("verify1.csv")
assert len(validation) == 48
for p in ps:
    subset = [v for v in validation if v["prompt"] == p]
    assert {v["arm"] for v in subset} == set("ABEF")
    assert {v["count"] for v in subset} == {"160"}
    assert len({(v["logits_sha256"], v["greedy_sha256"]) for v in subset}) == 1
for base in "ABDE":
    wins = sum(b["F"]["mean_ms"] < b[base]["mean_ms"] for b in blocks.values())
    print(f"F vs {base}: {wins}/48 blocks")
print("Verified E0-02: 240 runs, 30720 intervals, traces and paired estimates.")
