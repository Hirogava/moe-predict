"""Descriptive checks added after selection. Never used to choose a policy."""
from collections import defaultdict
from statistics import mean
from tables import read, a
import csv, math

def by_prompt(rows, test, base):
    per_input = defaultdict(dict)
    for r in rows:
        per_input[r['prompt_id'], r['repeat']][r['role']] = r
    arms = defaultdict(list)
    for (p, rep), v in per_input.items():
        x, y = v[test], v[base]
        assert x['block'] == y['block']
        arms[p].append((float(x['mean_ms']), float(y['mean_ms']),
                        int(x['position']) < int(y['position']), rep))
    return arms

def check(rows, e):
    test, base = e['test'], e['base']
    data = by_prompt(rows, test, base)
    assert len(data) == 6 and all(len(v) == 2 and {r[2] for r in v} == {True, False} for v in data.values())
    def gain(pairs):
        return 100 * (1 - mean(x for x, y, *_ in pairs) / mean(y for x, y, *_ in pairs))
    full = {p: gain(v) for p, v in data.items()}
    assert math.isclose(mean(full.values()), float(e['gain']), abs_tol=1e-10)
    excluded = [mean(q for p, q in full.items() if p != skip) for skip in full]
    result = dict(budget=e['budget'], pair=test+base, all_pct=mean(full.values()),
                  drop_one_min=min(excluded), drop_one_max=max(excluded))
    for label, pos, value in [('first_round', 3, '1'), ('second_round', 3, '2'),
                              ('test_before', 2, True), ('test_after', 2, False)]:
        subset = [[r for r in v if r[pos] == value] for v in data.values()]
        assert all(len(rr) == 1 for rr in subset)
        result[label] = mean(gain(rr) for rr in subset)
    return result

if __name__ == '__main__':
    by_budget = defaultdict(list)
    for row in read('V_observations'):
        by_budget[row['budget']].append(row)
    checks = [check(by_budget[e['budget']], e) for e in read('V_effects') if e['test'] == 'W']
    assert len(checks) == 16
    with open(a/'V_robustness.csv', 'w', encoding='utf8', newline='') as fp:
        out = csv.DictWriter(fp, fieldnames=checks[0].keys(), lineterminator='\n')
        out.writeheader()
        out.writerows(checks)
