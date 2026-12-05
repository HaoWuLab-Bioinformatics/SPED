"""Validate the released outer, inner, budget, proxy and ablation assignments."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def read(name):
    return pd.read_csv(ROOT/name, sep="\t", float_precision="round_trip")


def doc(name):
    return json.loads((ROOT/name).read_text())


def sha(name):
    return hashlib.sha256((ROOT/name).read_bytes()).hexdigest()


def check_split(train, test, inner, validation, size):
    assert len(set(train)) == len(train) and len(set(test)) == len(test)
    assert len(train) + len(test) == size
    assert not set(train) & set(test) and not set(inner) & set(validation)
    assert sorted(inner + validation) == sorted(train)


def verify_main():
    norman = {}
    nm = read("main/norman/splits/split_manifest.tsv")
    original = pd.read_csv(ROOT/"main/norman/splits/outer_source.csv")
    pairs = sorted(nm.condition.unique())
    assert len(pairs) == 128
    for (r, f), g in nm.groupby(["repeat", "fold"]):
        test, inner, val = (sorted(g[g.assignment == name].condition)
                            for name in ["outer_test", "inner_train", "inner_val"])
        train = sorted(inner + val)
        check_split(train, test, inner, val, 128)
        seed = g.split_seed.unique().item()
        frozen = original[(original.repeat == r) & (original.fold == f)]
        index = np.array_split(np.random.RandomState(seed).permutation(128), 5)[f-1]
        assert test == sorted(frozen[frozen.assignment == "test"].condition)
        assert test == sorted(pairs[k] for k in index)
        assert train == sorted(frozen[frozen.assignment == "train"].condition)
        seed = g.inner_seed.unique().item()
        index = np.random.RandomState(seed).permutation(len(train))[:int(np.ceil(.2*len(train)))]
        assert val == sorted(train[k] for k in index)
        norman[f"r{r}_f{f}"] = dict(outer_test=test, outer_train=train, inner_train=inner, inner_val=val)
    assert len(norman) == 20
    assert nm[nm.assignment == "outer_test"].groupby(["repeat","condition"]).size().eq(1).all()
    assert len(nm[nm.assignment=="outer_test"]) == 512
    jz = {}
    pm = read("main/jz/fold_manifest.tsv")
    primary = set(pm[pm.n_cells >= 30].canonical_id)
    assert len(pm.canonical_id.unique()) == 44 and len(primary) == 37
    for f in sorted((ROOT/"main/jz/splits").glob("r?_f?/split.json")):
        z = json.loads(f.read_text())
        train, test, inner, val = (z[k] for k in ["outer_train","outer_test","inner_train","inner_val"])
        check_split(train, test, inner, val, 44)
        fold = pm[pm.repeat == z["repeat"]]
        assert test == fold[fold.test_fold == z["fold"]].sort_values("pair_index").canonical_id.tolist()
        assert sorted(train) == sorted(fold[fold.test_fold != z["fold"]].canonical_id)
        chosen = np.random.default_rng(z["inner_seed"]).choice(sorted(train), int(np.ceil(.2*len(train))), replace=False)
        assert sorted(chosen) == val
        proxy = read(f.relative_to(ROOT).parent/"GEARS_proxy.tsv")
        assert proxy.cell_id.nunique() == 640 and proxy.canonical_identity.value_counts().eq(64).all()
        assert proxy.ctrl_training_target_rows.eq(0).all()
        jz[f.parent.name] = z
    assert len(jz) == 20 and sum(len(primary & set(z["outer_test"])) for z in jz.values()) == 148
    return norman, jz, primary


def verify_budgets(norman, jz, primary):
    tasks = doc("budget/splits/tasks.json")
    assert len(tasks) == 200
    seen, records, unique = {}, Counter(), {}
    for t in tasks:
        train, test, fit, validation = (t[x] for x in ["fit","test","inner_fit","inner_val"])
        assert len(train) == t["actual_budget"] and not set(train) & set(test)
        assert sorted(fit + validation) == sorted(train) and not set(fit) & set(validation)
        assert sha(t["split_source"]) == t["split_sha256"]
        key = t["dataset"], t["scope"]
        if key in seen:
            assert seen[key][0] <= set(train) and seen[key][1] == test
        seen[key] = set(train), test
        group = t["dataset"], t["budget"]
        if t["dataset"] == "Jz":
            assert test == jz[t["scope"]]["outer_test"] and set(train) <= set(jz[t["scope"]]["outer_train"])
            assert bool(t["reuse"]) == (t["budget"] == "full")
            if t["budget"] == "full":
                assert len(train) in [35,36] and train == jz[t["scope"]]["outer_train"]
            test = [p for p in test if p in primary]
        records[group] += len(test)
        unique.setdefault(group,set()).update(test)
    assert len(records) == 16
    for group, n in records.items():
        assert (n,len(unique[group])) == ((125,87) if group[0] == "Norman" else (148,37))


def verify_ablation(norman, jz):
    for ds, folds in [("norman",norman),("joungzhang",jz)]:
        spec = doc(f"ablation/{ds}/splits/fold_inputs.json")
        schedule = doc(f"ablation/{ds}/splits/schedule_manifest.json")
        assert set(folds) == set(spec) == set(schedule)
        for fold, z in spec.items():
            for role in ["outer_train","outer_test","inner_train","inner_val"]:
                assert z[role] == folds[fold][role]
            s = schedule[fold]
            step = s["selected_stage2_steps"]
            assert s["stage1_lrs"] == [.001]*50 and 0 <= step <= 50
            assert s["stage2_lrs_replayed"] == s["stage2_lrs_full"][:step]


if __name__ == "__main__":
    nm, jz, main_pairs = verify_main()
    verify_budgets(nm, jz, main_pairs)
    verify_ablation(nm, jz)
    for path, column in [("inputs/norman/gene_order.tsv","ensembl"), ("main/jz/genes.tsv","gene")]:
        genes = read(path)[column].to_numpy(str)
        assert len(genes) == len(set(genes)) == 2000
    print("Verified 20 main and 20 ablation folds per dataset, 200 budget tasks, and both gene axes")
