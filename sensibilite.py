from __future__ import annotations

import csv
import time
import numpy as np

from pso import BasePSO
from pso_regret import RegretMatchingPSO
from benchmarks import rastrigin, rosenbrock, create_default_knapsack
from runner import wilcoxon_pvalue

N_RUNS = 30
N_ITERS = 120
MIN_PROBS = [0.0, 0.05, 0.15]
SWARMS = [15, 30, 60]

# Ablation : avec 4 modes, un plancher de probabilité de 1/4 force une loi
# uniforme (chaque mode a exactement la probabilité 0,25), quels que soient les
# regrets. Tout le reste de l'algorithme (modes, gains, regrets calculés) est
# identique : seule l'influence des regrets sur le choix du mode disparaît.
UNIFORM_MIN_PROB = 0.25


def holm(pvals: list[float]) -> np.ndarray:
    """Correction de Holm-Bonferroni (contrôle de l'erreur de type I globale)."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def run_many(make_model) -> np.ndarray:
    finals = []
    for seed in range(1, N_RUNS + 1):
        model = make_model(seed)
        best_fit, _, _ = model.optimize(n_iters=N_ITERS)
        finals.append(best_fit)
    return np.array(finals, dtype=np.float64)


def summarize(finals: np.ndarray) -> dict:
    q1, med, q3 = np.percentile(finals, [25, 50, 75])
    return {
        "mean": float(np.mean(finals)),
        "std": float(np.std(finals)),
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
    }


def main() -> None:
    knapsack = create_default_knapsack(n_items=20, seed=123)
    problems = [
        {"name": "Rastrigin (dim=10)", "func": rastrigin, "dim": 10, "bounds": (-5.12, 5.12)},
        {"name": "Rosenbrock (dim=10)", "func": rosenbrock, "dim": 10, "bounds": (-5.0, 10.0)},
        {"name": "Sac a dos 0/1", "func": knapsack.evaluate, "dim": knapsack.dim, "bounds": (0.0, 1.0)},
    ]

    # Vérification précoce que le constructeur accepte `min_prob`
    try:
        RegretMatchingPSO(func=rastrigin, dim=2, bounds=(-1, 1), n_particles=5, seed=1, min_prob=0.05)
    except TypeError as exc:
        raise SystemExit(
            "RegretMatchingPSO n'accepte pas l'argument `min_prob` : adapter "
            f"make_rm() ci-dessous au nom réel du paramètre. Détail : {exc}"
        )

    rows = []
    t_start = time.perf_counter()

    for prob in problems:
        print(f"\n##### {prob['name']} #####")

        def make_base(n):
            return lambda seed: BasePSO(
                func=prob["func"], dim=prob["dim"], bounds=prob["bounds"], n_particles=n, seed=seed
            )

        def make_rm(n, mp):
            return lambda seed: RegretMatchingPSO(
                func=prob["func"], dim=prob["dim"], bounds=prob["bounds"],
                n_particles=n, seed=seed, min_prob=mp,
            )

        finals = {}
        for n in SWARMS:
            finals[(n, "BasePSO")] = run_many(make_base(n))
            for mp in MIN_PROBS:
                finals[(n, f"RM pmin={mp}")] = run_many(make_rm(n, mp))
            finals[(n, "RM uniforme")] = run_many(make_rm(n, UNIFORM_MIN_PROB))

        # Famille 1 : toutes les variantes RM vs BasePSO (même N)
        # Famille 2 : chaque RM(pmin) vs ablation uniforme (même N)
        keys_rm = [(n, f"RM pmin={mp}") for n in SWARMS for mp in MIN_PROBS]
        keys_cmp = keys_rm + [(n, "RM uniforme") for n in SWARMS]

        p_base = [wilcoxon_pvalue(finals[k], finals[(k[0], "BasePSO")]) for k in keys_cmp]
        p_base_h = holm(p_base)
        p_unif = [wilcoxon_pvalue(finals[k], finals[(k[0], "RM uniforme")]) for k in keys_rm]
        p_unif_h = holm(p_unif)

        p_base_map = {k: (p, ph) for k, p, ph in zip(keys_cmp, p_base, p_base_h)}
        p_unif_map = {k: (p, ph) for k, p, ph in zip(keys_rm, p_unif, p_unif_h)}

        print(f"{'N':>3} {'Config':<14} {'Médiane':>10} {'[Q1 ; Q3]':>24} {'Moy ± std':>22} {'p/Base':>9} {'p/Unif':>9}")
        for n in SWARMS:
            for cfg in ["BasePSO"] + [f"RM pmin={mp}" for mp in MIN_PROBS] + ["RM uniforme"]:
                k = (n, cfg)
                s = summarize(finals[k])
                pb = p_base_map.get(k, (None, None))
                pu = p_unif_map.get(k, (None, None))
                rows.append({
                    "probleme": prob["name"], "N": n, "config": cfg, **s,
                    "p_vs_base": pb[0], "p_vs_base_holm": pb[1],
                    "p_vs_uniforme": pu[0], "p_vs_uniforme_holm": pu[1],
                })
                fmt = lambda v: "      -  " if v is None else f"{v:9.2e}"
                print(
                    f"{n:>3} {cfg:<14} {s['median']:>10.3f} "
                    f"[{s['q1']:>9.3f} ; {s['q3']:>9.3f}] "
                    f"{s['mean']:>10.3f} ± {s['std']:>8.3f} {fmt(pb[0])} {fmt(pu[0])}"
                )

    with open("sensibilite.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nRésultats enregistrés dans sensibilite.csv ({time.perf_counter() - t_start:.0f} s).")
    print("p/Base et p/Unif : p-values de Wilcoxon brutes ; versions corrigées (Holm) dans le CSV.")


if __name__ == "__main__":
    main()