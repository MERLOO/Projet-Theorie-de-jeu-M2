import numpy as np


# --- FAMILLE 1 : FONCTIONS CONTINUES (Minimisation, idéal = 0.0) ---

def rastrigin(x: np.ndarray) -> float:
    """Terrain avec beaucoup de pièges (minimums locaux)."""
    A = 10.0
    return float(A * len(x) + np.sum(x ** 2 - A * np.cos(2.0 * np.pi * x)))


def rosenbrock(x: np.ndarray) -> float:
    """Vallée étroite et courbée, difficile à suivre jusqu'au fond."""
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


# --- FAMILLE 2 : PROBLÈME COMBINATOIRE (Sac à dos 0/1) ---

class KnapsackProblem:
    """
    Problème du sac à dos 0/1 adapté à un PSO continu :
    - Si la position x[i] > 0.5, on met l'objet i dans le sac (1), sinon non (0).
    - Comme le PSO minimise, on retourne -valeur_totale (plus c'est négatif, mieux c'est).
    """

    def __init__(self, weights: np.ndarray, values: np.ndarray, capacity: float):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.values = np.asarray(values, dtype=np.float64)
        self.capacity = float(capacity)
        self.dim = len(weights)

    def evaluate(self, x: np.ndarray) -> float:
        # Conversion continu [0, 1] -> binaire {0, 1}
        chosen = (x > 0.5).astype(np.float64)
        total_weight = float(np.sum(chosen * self.weights))
        total_value = float(np.sum(chosen * self.values))

        # Si le sac est trop lourd, on applique une pénalité proportionnelle au dépassement
        if total_weight > self.capacity:
            overweight = total_weight - self.capacity
            penalty = 1000.0 * overweight
            return -total_value + penalty

        # Minimisation : on inverse le signe de la valeur
        return -total_value


def create_default_knapsack(n_items: int = 20, seed: int = 123) -> KnapsackProblem:
    """Génère une instance reproductible du sac à dos avec n_items objets."""
    rng = np.random.default_rng(seed)
    weights = rng.integers(5, 30, size=n_items)
    values = rng.integers(10, 100, size=n_items)
    capacity = 0.5 * np.sum(weights)  # Capacité = moitié du poids total
    return KnapsackProblem(weights=weights, values=values, capacity=capacity)


if __name__ == "__main__":
    # Petit test rapide des 3 problèmes
    x_test = np.zeros(5)
    print(f"Rastrigin en 0 : {rastrigin(x_test)}")
    print(f"Rosenbrock en 0 : {rosenbrock(x_test)}")

    kp = create_default_knapsack(n_items=10)
    x_kp = np.array([1, 0, 1, 0, 1, 0, 0, 1, 0, 0], dtype=float)
    print(f"Score Sac à dos (négatif = valeur) : {kp.evaluate(x_kp)}")