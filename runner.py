from __future__ import annotations  # annotations `X | None` compatibles Python 3.8+

import time
import numpy as np
from pso import BasePSO
from pso_regret import RegretMatchingPSO
from benchmarks import rastrigin, rosenbrock, create_default_knapsack


def wilcoxon_pvalue(scores_a: np.ndarray, scores_b: np.ndarray) -> float | None:
    """
    Test de Wilcoxon apparié sur les 30 exécutions.
    Utilise SciPy si disponible, sinon un calcul exact/approché simple avec NumPy.
    """
    try:
        from scipy.stats import wilcoxon

        diffs = scores_a - scores_b
        if np.allclose(diffs, 0.0):
            return 1.0
        _, p_val = wilcoxon(scores_a, scores_b)
        return float(p_val)
    except ImportError:
        # Secours sans SciPy : test des rangs signés de Wilcoxon
        diffs = scores_a - scores_b
        non_zero = diffs[np.abs(diffs) > 1e-12]
        n = len(non_zero)
        if n == 0:
            return 1.0

        abs_diffs = np.abs(non_zero)
        order = np.argsort(abs_diffs)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)

        w_plus = float(np.sum(ranks[non_zero > 0]))
        w_minus = float(np.sum(ranks[non_zero < 0]))
        w_stat = min(w_plus, w_minus)

        mean_w = n * (n + 1) / 4.0
        std_w = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        if std_w == 0.0:
            return 1.0

        z = (w_stat - mean_w) / std_w
        # Approximation bilatérale de la p-value via la fonction d'erreur
        from math import erf, sqrt

        p_approx = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(z) / sqrt(2.0))))
        return float(np.clip(p_approx, 0.0, 1.0))


def convergence_iteration(history: list[float], tol_ratio: float = 0.01) -> int:
    """
    Retourne le premier tour où l'algorithme est proche de son score final
    (à tol_ratio près, en valeur relative).
    """
    final_val = history[-1]
    threshold = abs(final_val) * tol_ratio + 1e-9
    for idx, val in enumerate(history, start=1):
        if abs(val - final_val) <= threshold:
            return idx
    return len(history)


def hit_iteration(history, threshold: float) -> float:
    """
    Premier tour où le meilleur score est <= threshold (minimisation).
    Retourne NaN si le seuil n'est jamais atteint.
    """
    for idx, val in enumerate(history, start=1):
        if val <= threshold:
            return float(idx)
    return float("nan")


def exact_knapsack_optimum(problem, chunk_bits: int = 16) -> float | None:
    """
    Optimum exact du sac à dos par énumération de tous les sous-ensembles
    (2^n, raisonnable pour n = 20). Retourne la valeur au sens minimisation
    (c'est-à-dire -valeur_totale), ou None si les attributs sont introuvables.

    Les attributs attendus sont `values`, `weights` et `capacity` : vérifiez
    leurs noms dans benchmarks.py et adaptez-les si besoin.
    """
    values = getattr(problem, "values", None)
    weights = getattr(problem, "weights", None)
    capacity = getattr(problem, "capacity", None)
    if values is None or weights is None or capacity is None:
        print(
            "[avertissement] attributs values/weights/capacity introuvables dans "
            "KnapsackProblem : optimum exact non calculé (adapter exact_knapsack_optimum)."
        )
        return None

    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    n = len(values)
    shifts = np.arange(n)
    total = 1 << n
    step = 1 << chunk_bits
    best = 0.0
    for start in range(0, total, step):
        masks = np.arange(start, min(start + step, total), dtype=np.int64)
        bits = ((masks[:, None] >> shifts) & 1).astype(np.float64)
        w = bits @ weights
        v = bits @ values
        feasible = w <= capacity
        if np.any(feasible):
            best = max(best, float(np.max(v[feasible])))
    return -best


def run_experiment(
    name: str,
    func,
    dim: int,
    bounds: tuple[float, float],
    n_runs: int = 30,
    n_particles: int = 30,
    n_iters: int = 120,
    success_threshold: float | None = None,
    optimum: float | None = None,
) -> dict:
    """
    Lance n_runs exécutions indépendantes pour BasePSO et RegretMatchingPSO.

    success_threshold : un essai est un succès si son score final est <= ce seuil.
    optimum           : optimum connu (au sens minimisation) pour calculer l'écart relatif.
    """
    results = {}

    for algo_name in ["BasePSO", "RM-PSO"]:
        best_finals = []
        conv_iters = []
        hit_iters = []
        all_histories = []
        all_mode_histories = []

        t0 = time.perf_counter()
        for seed in range(1, n_runs + 1):
            if algo_name == "BasePSO":
                model = BasePSO(
                    func=func,
                    dim=dim,
                    bounds=bounds,
                    n_particles=n_particles,
                    seed=seed,
                )
            else:
                model = RegretMatchingPSO(
                    func=func,
                    dim=dim,
                    bounds=bounds,
                    n_particles=n_particles,
                    seed=seed,
                )

            best_fit, _, hist = model.optimize(n_iters=n_iters)
            best_finals.append(best_fit)
            conv_iters.append(convergence_iteration(hist))
            all_histories.append(hist)
            if success_threshold is not None:
                hit_iters.append(hit_iteration(hist, success_threshold))

            if algo_name == "RM-PSO":
                all_mode_histories.append(np.array(model.mode_history))

        elapsed = time.perf_counter() - t0
        arr_finals = np.array(best_finals, dtype=np.float64)
        q1, med, q3 = np.percentile(arr_finals, [25, 50, 75])

        res = {
            "finals": arr_finals,
            "best": float(np.min(arr_finals)),
            "mean": float(np.mean(arr_finals)),
            "std": float(np.std(arr_finals)),
            "median": float(med),
            "q1": float(q1),
            "q3": float(q3),
            "avg_conv_iter": float(np.mean(conv_iters)),
            "time_s": float(elapsed),
            "mean_history": np.mean(np.array(all_histories), axis=0),
            "mean_modes": np.mean(np.array(all_mode_histories), axis=0) if all_mode_histories else None,
            "success_threshold": success_threshold,
            "success_rate": None,
            "avg_hit_iter": None,
            "mean_gap_pct": None,
            "exact_rate": None,
        }

        if success_threshold is not None:
            res["success_rate"] = float(np.mean(arr_finals <= success_threshold))
            hits = np.array(hit_iters, dtype=np.float64)
            res["avg_hit_iter"] = float(np.nanmean(hits)) if np.any(~np.isnan(hits)) else float("nan")

        if optimum is not None:
            res["mean_gap_pct"] = float(np.mean((arr_finals - optimum) / abs(optimum)) * 100.0)
            res["exact_rate"] = float(np.mean(arr_finals <= optimum + 1e-9))

        results[algo_name] = res

    p_val = wilcoxon_pvalue(results["RM-PSO"]["finals"], results["BasePSO"]["finals"])
    results["p_value"] = p_val
    results["name"] = name

    print(f"\n=== {name} ({n_runs} essais, {n_iters} tours) ===")
    for algo_name in ["BasePSO", "RM-PSO"]:
        r = results[algo_name]
        print(
            f"{algo_name:8s} | Meilleur: {r['best']:9.4f} | "
            f"Moyenne: {r['mean']:9.4f} ± {r['std']:7.4f} | "
            f"Tour conv.: {r['avg_conv_iter']:5.1f} | Temps: {r['time_s']:5.2f}s"
        )
        print(
            f"{'':8s} | Médiane: {r['median']:9.4f} | "
            f"Q1: {r['q1']:9.4f} | Q3: {r['q3']:9.4f}"
        )
        if r["success_rate"] is not None:
            line = (
                f"{'':8s} | Succès (<= {success_threshold:.4g}): "
                f"{100 * r['success_rate']:5.1f}% | Tour d'atteinte moyen: {r['avg_hit_iter']:.1f}"
            )
            if r["mean_gap_pct"] is not None:
                line += (
                    f" | Écart moyen à l'optimum: {r['mean_gap_pct']:.2f}%"
                    f" | Optimum exact atteint: {100 * r['exact_rate']:.1f}%"
                )
            print(line)
    print(f"Wilcoxon (RM-PSO vs BasePSO) p-value : {p_val:.4e}")

    return results


def _tex_num(x: float, nd: int = 2) -> str:
    """Nombre au format LaTeX français : 15{,}21 (dans un environnement math)."""
    return f"{x:.{nd}f}".replace(".", "{,}")


def print_latex_table(all_results: list[dict]) -> None:
    """Affiche un tableau LaTeX (médiane, quartiles, succès) à coller dans le rapport."""
    print("\n% ---- Tableau LaTeX : médiane, quartiles et succès ----")
    print("\\begin{tabular}{llccc}")
    print("\\toprule")
    print("Problème & Algorithme & Médiane & $[Q_1 ; Q_3]$ & Succès (\\%) \\\\")
    print("\\midrule")
    for i, res in enumerate(all_results):
        for j, algo in enumerate(["BasePSO", "RM-PSO"]):
            r = res[algo]
            prob = f"\\multirow{{2}}{{*}}{{{res['name']}}}" if j == 0 else ""
            succ = "--" if r["success_rate"] is None else f"{100 * r['success_rate']:.0f}"
            print(
                f"{prob} & {algo} & ${_tex_num(r['median'])}$ & "
                f"$[{_tex_num(r['q1'])} ; {_tex_num(r['q3'])}]$ & {succ} \\\\"
            )
        if i < len(all_results) - 1:
            print("\\midrule")
    print("\\bottomrule")
    print("\\end{tabular}")


if __name__ == "__main__":
    knapsack = create_default_knapsack(n_items=20, seed=123)
    knapsack_opt = exact_knapsack_optimum(knapsack)

    # Seuils de succès : choix à justifier dans le rapport (voir Partie E).
    # - Rastrigin / Rosenbrock : score final <= seuil fixé a priori.
    # - Sac à dos : solution à moins de 1 % de l'optimum exact.
    knapsack_threshold = None if knapsack_opt is None else knapsack_opt + 0.01 * abs(knapsack_opt)

    all_results = []

    all_results.append(
        run_experiment(
            name="Rastrigin (dim=10)",
            func=rastrigin,
            dim=10,
            bounds=(-5.12, 5.12),
            n_runs=30,
            n_particles=30,
            n_iters=120,
            success_threshold=10.0,
        )
    )

    all_results.append(
        run_experiment(
            name="Rosenbrock (dim=10)",
            func=rosenbrock,
            dim=10,
            bounds=(-5.0, 10.0),
            n_runs=30,
            n_particles=30,
            n_iters=120,
            success_threshold=100.0,
        )
    )

    all_results.append(
        run_experiment(
            name="Sac a dos 0/1 (20 objets)",
            func=knapsack.evaluate,
            dim=knapsack.dim,
            bounds=(0.0, 1.0),
            n_runs=30,
            n_particles=30,
            n_iters=120,
            success_threshold=knapsack_threshold,
            optimum=knapsack_opt,
        )
    )

    print_latex_table(all_results)