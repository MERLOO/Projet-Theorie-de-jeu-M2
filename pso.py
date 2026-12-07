import numpy as np


class BasePSO:
    """
    PSO standard pour un problème de MINIMISATION continue.
    """

    def __init__(
        self,
        func,
        dim: int,
        bounds: tuple[float, float],
        n_particles: int = 30,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        seed: int = 42,
    ):
        self.func = func
        self.dim = dim
        self.low, self.high = bounds
        self.n_particles = n_particles
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.rng = np.random.default_rng(seed)

        # Positions initiales aléatoires dans [low, high]
        self.x = self.rng.uniform(self.low, self.high, size=(n_particles, dim))

        # Vitesses initiales petites (proportionnelles à la taille de la zone)
        span = self.high - self.low
        self.v = self.rng.uniform(-0.1 * span, 0.1 * span, size=(n_particles, dim))

        # Évaluation initiale
        self.fitness = np.apply_along_axis(self.func, 1, self.x)

        # Meilleures positions personnelles et scores associés
        self.p_best_x = self.x.copy()
        self.p_best_fit = self.fitness.copy()

        # Meilleure position globale de l'essaim
        best_idx = int(np.argmin(self.p_best_fit))
        self.g_best_x = self.p_best_x[best_idx].copy()
        self.g_best_fit = float(self.p_best_fit[best_idx])

    def step(self) -> float:
        """
        Exécute une itération complète du PSO et retourne le meilleur score global.
        """
        r1 = self.rng.random((self.n_particles, self.dim))
        r2 = self.rng.random((self.n_particles, self.dim))

        cognitive = self.c1 * r1 * (self.p_best_x - self.x)
        social = self.c2 * r2 * (self.g_best_x - self.x)

        self.v = self.w * self.v + cognitive + social
        self.x = np.clip(self.x + self.v, self.low, self.high)

        # Mise à jour des scores
        self.fitness = np.apply_along_axis(self.func, 1, self.x)

        improved = self.fitness < self.p_best_fit
        self.p_best_x[improved] = self.x[improved]
        self.p_best_fit[improved] = self.fitness[improved]

        best_idx = int(np.argmin(self.p_best_fit))
        if self.p_best_fit[best_idx] < self.g_best_fit:
            self.g_best_fit = float(self.p_best_fit[best_idx])
            self.g_best_x = self.p_best_x[best_idx].copy()

        return self.g_best_fit

    def optimize(self, n_iters: int = 100) -> tuple[float, np.ndarray, list[float]]:
        """
        Lance l'optimisation sur n_iters tours et retourne :
        (meilleur_score, meilleure_position, historique_meilleur_score)
        """
        history = []
        for _ in range(n_iters):
            best_val = self.step()
            history.append(best_val)
        return self.g_best_fit, self.g_best_x, history
        
if __name__ == "__main__":
    def sphere(x: np.ndarray) -> float:
        # Meilleure solution possible : 0.0 (quand x = [0, 0, ...])
        return float(np.sum(x ** 2))

    pso = BasePSO(
        func=sphere,
        dim=5,
        bounds=(-5.12, 5.12),
        n_particles=20,
        seed=42,
    )
    best_fit, best_x, history = pso.optimize(n_iters=100)

    print(f"Meilleur score au début : {history[0]:.6f}")
    print(f"Meilleur score à la fin : {best_fit:.6f}")
    print(f"Position trouvée : {np.round(best_x, 4)}")