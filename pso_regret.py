import numpy as np
from pso import BasePSO
from regret_calcul import RegretMatchingController


class RegretMatchingPSO(BasePSO):
    """
    PSO hybride avec Regret Matching sur 4 modes :
      0 = Scout (exploration)
      1 = Closer (exploitation personnelle)
      2 = Follower (convergence globale)
      3 = Diverger (petit saut anti-stagnation)
    """

    def __init__(
        self,
        func,
        dim: int,
        bounds: tuple[float, float],
        n_particles: int = 30,
        min_prob: float = 0.05,
        seed: int = 42,
    ):
        super().__init__(
            func=func,
            dim=dim,
            bounds=bounds,
            n_particles=n_particles,
            w=0.7,
            c1=1.5,
            c2=1.5,
            seed=seed,
        )

        self.n_strategies = 4
        self.rm = RegretMatchingController(
            n_particles=n_particles,
            n_strategies=self.n_strategies,
            min_prob=min_prob,
            seed=seed + 1000,
        )

        # Moyenne glissante du gain par mode pour estimer les gains contrefactuels
        self.strategy_avg_gain = np.zeros(self.n_strategies, dtype=np.float64)
        self.strategy_counts = np.zeros(self.n_strategies, dtype=np.float64)

        # Historique des proportions de modes à chaque tour (utile pour la Partie F)
        self.mode_history: list[np.ndarray] = []

    def _compute_new_positions(self, modes: np.ndarray) -> np.ndarray:
        """
        Calcule les nouvelles positions selon le mode choisi par chaque particule.
        """
        span = self.high - self.low
        r1 = self.rng.random((self.n_particles, self.dim))
        r2 = self.rng.random((self.n_particles, self.dim))

        # Paramètres par défaut
        w_vec = np.full(self.n_particles, 0.7)
        c1_vec = np.full(self.n_particles, 1.5)
        c2_vec = np.full(self.n_particles, 1.5)

        # Mode 0 : Scout (plus d'inertie, recherche plus large)
        m0 = modes == 0
        w_vec[m0] = 0.85
        c1_vec[m0] = 1.2
        c2_vec[m0] = 1.0

        # Mode 1 : Closer (focalisé sur p_best)
        m1 = modes == 1
        w_vec[m1] = 0.55
        c1_vec[m1] = 2.0
        c2_vec[m1] = 1.0

        # Mode 2 : Follower (focalisé sur g_best)
        m2 = modes == 2
        w_vec[m2] = 0.60
        c1_vec[m2] = 1.0
        c2_vec[m2] = 2.0

        cog = c1_vec[:, np.newaxis] * r1 * (self.p_best_x - self.x)
        soc = c2_vec[:, np.newaxis] * r2 * (self.g_best_x - self.x)

        self.v = w_vec[:, np.newaxis] * self.v + cog + soc
        new_x = self.x + self.v

        # Mode 3 : Diverger (petit saut aléatoire autour de la position actuelle)
        m3 = modes == 3
        if np.any(m3):
            kick = self.rng.normal(0.0, 0.08 * span, size=(int(np.sum(m3)), self.dim))
            new_x[m3] = self.x[m3] + kick

        return np.clip(new_x, self.low, self.high)

    def step(self) -> float:
        prev_fit = self.fitness.copy()

        # 1. Chaque particule choisit un mode selon ses regrets
        modes, probs = self.rm.select_strategies()
        proportions = np.mean(probs, axis=0)
        self.mode_history.append(proportions)

        # 2. Mise à jour des positions et évaluation
        self.x = self._compute_new_positions(modes)
        self.fitness = np.apply_along_axis(self.func, 1, self.x)

        # 3. Calcul du gain réel normalisé
        realized_gains = self.rm.normalize_reward(prev_fit, self.fitness)

        # 4. Mise à jour des moyennes glissantes par mode
        for s in range(self.n_strategies):
            mask = modes == s
            if np.any(mask):
                n_s = float(np.sum(mask))
                mean_s = float(np.mean(realized_gains[mask]))
                total = self.strategy_counts[s] + n_s
                self.strategy_avg_gain[s] = (
                    self.strategy_avg_gain[s] * self.strategy_counts[s] + mean_s * n_s
                ) / total
                self.strategy_counts[s] = total

        # 5. Estimation des gains contrefactuels pour chaque mode
        cf_gains = np.tile(self.strategy_avg_gain, (self.n_particles, 1))
        # Pour le mode réellement joué, on met le gain réellement obtenu
        row_idx = np.arange(self.n_particles)
        cf_gains[row_idx, modes] = realized_gains

        # 6. Mise à jour des regrets
        self.rm.update_regrets(modes, realized_gains, cf_gains)

        # 7. Mise à jour de p_best et g_best
        improved = self.fitness < self.p_best_fit
        self.p_best_x[improved] = self.x[improved]
        self.p_best_fit[improved] = self.fitness[improved]

        best_idx = int(np.argmin(self.p_best_fit))
        if self.p_best_fit[best_idx] < self.g_best_fit:
            self.g_best_fit = float(self.p_best_fit[best_idx])
            self.g_best_x = self.p_best_x[best_idx].copy()

        return self.g_best_fit


if __name__ == "__main__":
    def rastrigin(x: np.ndarray) -> float:
        # Fonction piégeuse avec beaucoup de minimums locaux ; minimum global = 0.0 en [0, ..., 0]
        A = 10.0
        return float(A * len(x) + np.sum(x ** 2 - A * np.cos(2.0 * np.pi * x)))

    rm_pso = RegretMatchingPSO(
        func=rastrigin,
        dim=10,
        bounds=(-5.12, 5.12),
        n_particles=30,
        seed=42,
    )
    best_fit, best_x, history = rm_pso.optimize(n_iters=150)

    print(f"Rastrigin (dim=10) | Début : {history[0]:.4f} -> Fin : {best_fit:.4f}")
    final_props = np.round(rm_pso.mode_history[-1], 3)
    print(f"Proportions moyennes des modes au dernier tour [0, 1, 2, 3] : {final_props}")