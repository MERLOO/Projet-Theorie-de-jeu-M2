import numpy as np


class RegretMatchingController:
    """
    Gère les 'regrets' de chaque particule sur un nombre fixe de modes (stratégies).
    """

    def __init__(self, n_particles: int, n_strategies: int, min_prob: float = 0.05, seed: int = 42):
        self.n_particles = n_particles
        self.n_strategies = n_strategies
        self.min_prob = min_prob
        self.rng = np.random.default_rng(seed)

        # Regrets cumulés pour chaque particule et chaque mode : forme (n_particles, n_strategies)
        self.cum_regrets = np.zeros((n_particles, n_strategies), dtype=np.float64)

        # Dernier mode choisi par chaque particule
        self.last_strategies = self.rng.integers(0, n_strategies, size=n_particles)

    def normalize_reward(self, prev_fitness: np.ndarray, curr_fitness: np.ndarray) -> np.ndarray:
        """
        Calcule un gain normalisé entre -1 et +1 (cas de MINIMISATION).
        Si curr_fitness < prev_fitness, la solution s'est améliorée -> gain > 0.
        """
        diff = prev_fitness - curr_fitness
        denom = np.abs(prev_fitness) + 1e-12
        raw_gain = diff / denom
        return np.clip(raw_gain, -1.0, 1.0)

    def update_regrets(
        self,
        chosen_strategies: np.ndarray,
        realized_gains: np.ndarray,
        counterfactual_gains: np.ndarray,
    ) -> None:
        """
        Met à jour les regrets après un tour.
        - chosen_strategies : mode réellement joué par chaque particule, forme (n_particles,)
        - realized_gains : gain obtenu avec ce mode, forme (n_particles,)
        - counterfactual_gains : gain estimé si elle avait joué chaque mode s', forme (n_particles, n_strategies)
        """
        # On compare ce qu'elle aurait pu avoir (counterfactual_gains) à ce qu'elle a eu (realized_gains)
        diff_regret = counterfactual_gains - realized_gains[:, np.newaxis]

        # On ajoute au regret cumulé, en gardant minimum 0 (on ne garde pas de regret négatif)
        self.cum_regrets = np.maximum(0.0, self.cum_regrets + diff_regret)
        self.last_strategies = chosen_strategies.copy()

    def get_probabilities(self) -> np.ndarray:
        """
        Transforme les regrets positifs en probabilités de choisir chaque mode.
        """
        pos_regrets = np.maximum(0.0, self.cum_regrets)
        sums = np.sum(pos_regrets, axis=1, keepdims=True)

        # Si la somme des regrets est > 0, proportionnel au regret ; sinon répartition égale
        uniform_probs = np.ones((self.n_particles, self.n_strategies), dtype=np.float64) / self.n_strategies
        probs = np.where(sums > 1e-12, pos_regrets / np.maximum(sums, 1e-12), uniform_probs)

        # Petit plancher min_prob pour qu'aucun mode ne devienne totalement impossible à tester
        if self.min_prob > 0.0:
            probs = (1.0 - self.min_prob) * probs + self.min_prob * uniform_probs
            probs /= np.sum(probs, axis=1, keepdims=True)

        return probs

    def select_strategies(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Tire au sort le mode de chaque particule selon ses probabilités actuelles.
        Retourne (modes_choisis, probabilites).
        """
        probs = self.get_probabilities()
        chosen = np.zeros(self.n_particles, dtype=np.int64)

        for i in range(self.n_particles):
            chosen[i] = self.rng.choice(self.n_strategies, p=probs[i])

        self.last_strategies = chosen
        return chosen, probs


if __name__ == "__main__":
    ctrl = RegretMatchingController(n_particles=5, n_strategies=4)

    for step in range(5):
        modes, probs = ctrl.select_strategies()
        prev_fit = np.array([100.0, 80.0, 50.0, 120.0, 60.0])
        curr_fit = prev_fit - ctrl.rng.uniform(-5.0, 15.0, size=5)

        gains = ctrl.normalize_reward(prev_fit, curr_fit)
        # Exemple simple : gain contrefactuel simulé pour chaque stratégie
        cf_gains = np.tile(gains[:, np.newaxis], (1, 4)) + ctrl.rng.normal(0, 0.1, size=(5, 4))
        ctrl.update_regrets(modes, gains, cf_gains)

        print(f"Tour {step + 1} | Modes : {modes} | Gains : {np.round(gains, 3)}")