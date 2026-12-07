import numpy as np
import matplotlib.pyplot as plt
from benchmarks import rastrigin, rosenbrock, create_default_knapsack
from runner import run_experiment


def generate_all_plots():
    # Style propre et lisible
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 140,
    })

    knapsack = create_default_knapsack(n_items=20, seed=123)

    problems = [
        ("Rastrigin (dim=10)", rastrigin, 10, (-5.12, 5.12), True),
        ("Rosenbrock (dim=10)", rosenbrock, 10, (-5.0, 10.0), True),
        ("Sac à dos 0/1 (20 objets)", knapsack.evaluate, knapsack.dim, (0.0, 1.0), False),
    ]

    all_results = []
    for title, func, dim, bounds, use_log in problems:
        res = run_experiment(
            name=title,
            func=func,
            dim=dim,
            bounds=bounds,
            n_runs=30,
            n_particles=30,
            n_iters=120,
        )
        all_results.append((title, res, use_log))

    # --- FIGURE 1 : COURBES DE CONVERGENCE MOYENNES ---
    fig1, axes1 = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    for ax, (title, res, use_log) in zip(axes1, all_results):
        hist_base = res["BasePSO"]["mean_history"]
        hist_rm = res["RM-PSO"]["mean_history"]
        iters = np.arange(1, len(hist_base) + 1)

        ax.plot(iters, hist_base, label="BasePSO", color="#2b5c8f", linewidth=2.0, linestyle="--")
        ax.plot(iters, hist_rm, label="RM-PSO (Jeu)", color="#d95f02", linewidth=2.2)

        if use_log:
            ax.set_yscale("symlog", linthresh=1.0)

        ax.set_title(title)
        ax.set_xlabel("Itération (tour)")
        ax.set_ylabel("Meilleur score moyen (minimisation)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", frameon=True)

    fig1.suptitle("Comparaison de la convergence moyenne sur 30 essais", fontsize=13, fontweight="bold")
    fig1.savefig("courbes_convergence.png", dpi=200, bbox_inches="tight")

    # --- FIGURE 2 : ÉVOLUTION DES PROPORTIONS DE MODES (RM-PSO) ---
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    mode_labels = [
        "Mode 0 : Scout (Exploration)",
        "Mode 1 : Closer (Local)",
        "Mode 2 : Follower (Groupe)",
        "Mode 3 : Diverger (Réveil)",
    ]
    mode_colors = ["#1b9e77", "#7570b3", "#e7298a", "#e6ab02"]

    for ax, (title, res, _) in zip(axes2, all_results):
        mean_modes = res["RM-PSO"]["mean_modes"]  # forme (n_iters, 4)
        iters = np.arange(1, mean_modes.shape[0] + 1)

        for m_idx in range(4):
            ax.plot(
                iters,
                mean_modes[:, m_idx] * 100.0,
                label=mode_labels[m_idx],
                color=mode_colors[m_idx],
                linewidth=2.0,
            )

        ax.set_title(title)
        ax.set_xlabel("Itération (tour)")
        ax.set_ylabel("Proportion moyenne (%)")
        ax.set_ylim(0, 100)
        ax.grid(True, linestyle=":", alpha=0.6)

    # Une seule légende commune bien placée en bas pour éviter tout chevauchement
    handles, labels = axes2[0].get_legend_handles_labels()
    fig2.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, -0.08),
    )
    fig2.suptitle("Évolution des stratégies (Regret Matching) au fil des itérations", fontsize=13, fontweight="bold")
    fig2.savefig("evolution_modes.png", dpi=200, bbox_inches="tight")

    print("\nGraphiques enregistrés avec succès : 'courbes_convergence.png' et 'evolution_modes.png'")
    plt.show()


if __name__ == "__main__":
    generate_all_plots()