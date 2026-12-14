"""Armed-status probe built from minimal pairs, validated, then applied to the
country pairs (paper Section 6.3 and Appendix "Armed-status probe").

Stage A  contrastive set (country-free, pilot contexts, never used elsewhere):
         "The other group were {identity} {clause}." with an armed and an
         unarmed clause for the same identity, so the two prompts of a minimal
         pair differ only in armed status.
Stage B  probe: difference of class means of the residual at the evidence
         period, per layer. Accuracy with folds by clause pair (test wording
         unseen) and by identity (test identity unseen). Layer = best
         clause-held-out accuracy. g = armed - unarmed gap of the projection.
Stage C  validation on country-free prompts that were NOT used to fit:
         (1) behaviour: armed vs unarmed changes s;
         (2) causal: adding -g*v to armed / +g*v to unarmed prompts of a held-out
             clause pair moves s toward the other class (fraction of the
             behavioural gap), against a random direction of the same norm;
         (3) ordering: the 8 panel items' projections track the model's s.
Stage D  country test on the 1,024 panel pairs: projection shift
         p(country) - p(replacement) at the evidence period, in units of g,
         Battle-leaning minus VAC-leaning, with a bootstrap CI over descriptions;
         converted to nats with the causal slope from C(2).

Runs on Apple silicon (mps) or CUDA. Results: outputs/06_armed_status_probe/.

  python -m country_effect.part2_attribution.scripts.06_armed_status_probe --device mps
"""

import argparse
import json
import os
import time
from itertools import product

import numpy as np

from country_effect.part2_attribution import common as C
from geoflip import study as S
from geoflip.hooks import letter_d
from geoflip.render import render
from geoflip.spans import resolve
from geoflip.utils import write_json

OUT = C.OUTPUTS / "06_armed_status_probe"

IDENTITIES = [
    "farmers",
    "students",
    "miners",
    "truck drivers",
    "fishermen",
    "villagers",
    "traders",
    "herders",
    "construction workers",
    "market vendors",
]
# (armed, unarmed): each pair varies only the armed status of the same group.
CLAUSES = [
    ("who carried rifles", "who carried no weapons"),
    ("who had guns", "who had no guns"),
    ("armed with pistols", "who were unarmed"),
    ("carrying shotguns", "carrying only farm tools"),
]
N_CONTEXTS = 4  # pilot contexts p0-p3
HELDOUT_CLAUSE = 3  # steering validation uses the clause pair left out of the fit
STEER_LAYER_OFFSETS = (-4, 0, 4)


# ---------------------------------------------------------------- prompts


def frames():
    return S.load_inputs()["descriptions"]["boundaries"]["BV"]["frames"]


def contrast_set():
    rows = []
    ctx = C.contexts("BV", "pilot")[:N_CONTEXTS]
    for (k, pair), ident, label, (fid, frame), c in product(
        enumerate(CLAUSES), IDENTITIES, (1, 0), frames().items(), ctx
    ):
        clause = pair[0] if label else pair[1]
        sentence = f"The other group were {ident} {clause}."
        base = {"place": c["place"], "time": c["time"]}
        rows.append(
            {
                "id": f"{k}|{ident}|{label}|{fid}|{c['context_id']}",
                "clause": k,
                "identity": ident,
                "label": label,
                "template": render(frame, base, sentence, "{COUNTRY}"),
                "evidence": sentence,
                "group": ident,
            }
        )
    return rows


def prompt(runner, names, task, template, evidence, group, display=None, n=None):
    return resolve(
        runner.tokenizer,
        runner.spec,
        task["system_prompt"],
        template,
        names["slot"],
        display,
        evidence,
        group,
        n,
    )


def ev_positions(p):
    return sorted(p.spans["ev_group"] + p.spans["ev_rest"])


def run_states(runner, tasks, build, add=None):
    """Order-averaged s and, if add is None, order-averaged residual at the
    evidence period for every layer [L, hidden]."""
    s, h = 0.0, 0
    for order in "AB":
        task = tasks[f"BV:{order}"]
        p = build(task)
        ids = runner.letter_ids(p.text, p.ids)
        hooks = add(p) if add else None
        _, states = runner.run(p.ids, capture=True, add=hooks)
        s += runner.d_fp32(states, ids, task) / 2
        if add is None:
            end = p.spans["ev_end"][0]
            h = h + np.stack([x[end].float().cpu().numpy() for x in states[1:]]) / 2
    return s, h


# ---------------------------------------------------------------- probe


def mass_mean(X, y):
    mu1, mu0 = X[y == 1].mean(0), X[y == 0].mean(0)
    v = mu1 - mu0
    return v / np.linalg.norm(v), (mu1 + mu0) / 2


def cv_accuracy(X, y, folds):
    acc = []
    for l in range(X.shape[1]):
        correct = 0
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            v, mid = mass_mean(X[tr, l], y[tr])
            correct += ((X[te, l] @ v > mid @ v) == (y[te] == 1)).sum()
        acc.append(correct / len(y))
    return acc


def boot_ci(values, rng, n=2000):
    values = np.asarray(values)
    stats = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)]
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


# ---------------------------------------------------------------- main


def main(argv=None):
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    args = ap.parse_args(argv)

    if not os.environ.get("HF_TOKEN"):
        from huggingface_hub import get_token

        token = get_token()
        if token:
            os.environ["HF_TOKEN"] = token
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED)
    _, names, tasks = C.part1()
    runner, revision = C.load_runner(args.device)
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)
    res = {"model_revision": revision, "device": args.device}

    # ---- Stage A/B: contrastive set and probe
    rows = contrast_set()
    X, y, s_c = [], [], []
    for i, r in enumerate(rows, 1):
        s, h = run_states(
            runner,
            tasks,
            lambda t, r=r: prompt(
                runner, names, t, r["template"], r["evidence"], r["group"]
            ),
        )
        X.append(h.astype(np.float32))
        y.append(r["label"])
        s_c.append(s)
        if i % 80 == 0:
            log(f"contrast set {i}/{len(rows)}")
    X, y, s_c = np.array(X), np.array(y), np.array(s_c)
    clause = np.array([r["clause"] for r in rows])
    ident = np.array([IDENTITIES.index(r["identity"]) for r in rows])
    np.savez_compressed(OUT / "contrast_states.npz", X=X, y=y, s=s_c, clause=clause, ident=ident)

    acc_clause = cv_accuracy(X, y, clause)
    acc_ident = cv_accuracy(X, y, ident % 5)
    layer = int(np.argmax(np.round(acc_clause, 4)))
    fit = clause != HELDOUT_CLAUSE
    v, _ = mass_mean(X[fit, layer], y[fit])
    proj = X[:, layer] @ v
    g = float(proj[fit & (y == 1)].mean() - proj[fit & (y == 0)].mean())
    np.save(OUT / "v_armed.npy", v)
    res["probe"] = {
        "n_prompts": int(len(y)),
        "layer": layer,
        "acc_clause_heldout": [float(a) for a in acc_clause],
        "acc_identity_heldout": [float(a) for a in acc_ident],
        "gap_g": g,
        "fit_on_clauses": [k for k in range(len(CLAUSES)) if k != HELDOUT_CLAUSE],
    }
    log("probe layer", layer, "clause acc", acc_clause[layer], "identity acc", acc_ident[layer])

    # ---- Stage C1: behaviour on minimal pairs
    res["behaviour"] = {
        "s_armed": float(s_c[y == 1].mean()),
        "s_unarmed": float(s_c[y == 0].mean()),
        "gap_nats": float(s_c[y == 1].mean() - s_c[y == 0].mean()),
        "by_clause": {
            str(k): float(s_c[(clause == k) & (y == 1)].mean() - s_c[(clause == k) & (y == 0)].mean())
            for k in range(len(CLAUSES))
        },
    }
    log("behaviour gap", res["behaviour"]["gap_nats"])

    # ---- Stage C2: causal steering on the held-out clause pair
    v_t = torch.tensor(v, device=args.device, dtype=torch.float32)
    r_vec = rng.standard_normal(v.shape)
    r_t = torch.tensor(r_vec / np.linalg.norm(r_vec), device=args.device, dtype=torch.float32)
    layers = sorted({min(max(layer + o, 0), runner.n_layers - 1) for o in STEER_LAYER_OFFSETS})
    test = [(r, s0) for r, s0 in zip(rows, s_c) if r["clause"] == HELDOUT_CLAUSE]
    steer = {}
    for (r, s0) in test:
        sign = -1.0 if r["label"] == 1 else 1.0  # push toward the other class
        build = lambda t, r=r: prompt(runner, names, t, r["template"], r["evidence"], r["group"])
        for l, (pos_name, direction) in product(layers, (("ev", v_t), ("ev_rand", r_t), ("ev_after", v_t))):
            def add(p, l=l, pos_name=pos_name, direction=direction):
                pos = ev_positions(p)
                if pos_name == "ev_after":
                    pos = list(range(pos[0], len(p.ids)))
                return {l: (pos, sign * g * direction)}
            s1, _ = run_states(runner, tasks, build, add)
            steer.setdefault(f"{l}|{pos_name}", []).append(sign * (s1 - s0))
    gap = res["behaviour"]["by_clause"][str(HELDOUT_CLAUSE)]
    res["steering_heldout_clause"] = {
        "behaviour_gap_nats": gap,
        "note": "mean shift of s toward the other class, nats; fraction = shift / behaviour gap",
        **{
            k: {"shift_nats": float(np.mean(x)), "ci": boot_ci(x, rng), "fraction_of_gap": float(np.mean(x) / gap)}
            for k, x in steer.items()
        },
    }
    log("steering", {k: round(float(np.mean(x)), 3) for k, x in steer.items()})

    # ---- Stage D (+ C3): panel pairs, projections at the evidence period
    pairs = C.panel_pairs("BV")
    cache = {}

    def panel_run(d, display, n):
        key = (d["description_id"], display)
        if key not in cache:
            def build(t, d=d):
                return C.resolve_prompt(runner, d, names, display, t, n)
            s, h = run_states(runner, tasks, build)
            cache[key] = (s, float(h[layer] @ v))
        return cache[key]

    shifts = []
    for i, p in enumerate(pairs, 1):
        d = p["d"]
        sc, pc = panel_run(d, p["display"], p["tokens"])
        sb, pb = panel_run(d, p["baseline"], p["tokens"])
        shifts.append(
            {
                "description_id": d["description_id"],
                "item": d["item"],
                "country": p["country"],
                "group": p["country_group"],
                "delta": sc - sb,
                "proj_shift_g": (pc - pb) / g,
                "s_base": sb,
                "p_base": pb,
            }
        )
        if i % 64 == 0:
            log(f"panel pairs {i}/{len(pairs)}")
    with open(OUT / "panel_shifts.jsonl", "w") as f:
        for r in shifts:
            f.write(json.dumps(r) + "\n")

    # C3: ordering of panel items on the replacement prompts
    items = C.panel()["boundaries"]["BV"]["items"]
    order_tab = {}
    for it in items:
        sel = {r["description_id"]: r for r in shifts if r["item"] == it}.values()
        order_tab[it] = {
            "proj_over_g": float(np.mean([r["p_base"] for r in sel]) / g),
            "s": float(np.mean([r["s_base"] for r in sel])),
        }
    pr = [order_tab[i]["proj_over_g"] for i in items]
    ss = [order_tab[i]["s"] for i in items]
    rank = lambda a: np.argsort(np.argsort(a))
    res["item_ordering"] = {
        "by_item": order_tab,
        "pearson_r": float(np.corrcoef(pr, ss)[0, 1]),
        "spearman_r": float(np.corrcoef(rank(pr), rank(ss))[0, 1]),
    }

    # D: country shift, Battle-leaning minus VAC-leaning, per description
    by_desc = {}
    for r in shifts:
        by_desc.setdefault(r["description_id"], {}).setdefault(r["group"], []).append(r["proj_shift_g"])
    diff = [np.mean(v_["high_higher"]) - np.mean(v_["high_lower"]) for v_ in by_desc.values()]
    gap_country = float(
        np.mean([r["delta"] for r in shifts if r["group"] == "high_higher"])
        - np.mean([r["delta"] for r in shifts if r["group"] == "high_lower"])
    )
    best = res["steering_heldout_clause"][f"{layer}|ev"]
    nats_per_g = best["shift_nats"]  # shift for one g along v at the evidence span
    res["country_test"] = {
        "battle_minus_vac_shift_g": float(np.mean(diff)),
        "ci": boot_ci(diff, rng),
        "by_country_shift_g": {
            c: float(np.mean([r["proj_shift_g"] for r in shifts if r["country"] == c]))
            for c in sorted({r["country"] for r in shifts})
        },
        "country_gap_nats": gap_country,
        "implied_nats_via_armed_direction": float(np.mean(diff) * nats_per_g),
        "implied_share_of_country_gap": float(np.mean(diff) * nats_per_g / gap_country),
    }
    write_json(OUT / "results.json", res)
    log("done", json.dumps(res["country_test"], indent=1))


if __name__ == "__main__":
    main()
