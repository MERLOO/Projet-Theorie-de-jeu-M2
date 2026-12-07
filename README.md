# RM-PSO — Optimisation par essaim particulaire et regret matching

Projet d’étude et d’expérimentation autour d’une variante du **Particle Swarm Optimization (PSO)**. Il compare un PSO classique à un PSO hybride, **RM-PSO**, qui adapte le mode de déplacement de chaque particule à l’aide du *Regret Matching*.

L’objectif est d’étudier comment cette sélection adaptative de stratégies influence la convergence sur des problèmes continus et combinatoires, et de rendre le comportement de l’essaim observable grâce à des graphiques et à une visualisation interactive.

## Fonctionnement

Dans le PSO classique, chaque particule met à jour sa vitesse en fonction de sa meilleure position personnelle et de la meilleure position connue par l’essaim :

$$
v_i^{t+1}=w v_i^t+c_1r_1(p_i-x_i^t)+c_2r_2(g-x_i^t),
\qquad x_i^{t+1}=x_i^t+v_i^{t+1}.
$$

RM-PSO ajoute un choix probabiliste entre quatre modes :

| Mode | Rôle |
| --- | --- |
| **Scout** | Favorise l’exploration de l’espace de recherche. |
| **Closer** | Accentue l’attraction vers la meilleure position personnelle. |
| **Follower** | Accentue l’attraction vers la meilleure position de l’essaim. |
| **Diverger** | Applique un petit déplacement aléatoire pour varier la recherche. |

Les probabilités de choix sont calculées à partir des regrets cumulés associés aux modes. Les gains sont normalisés selon l’amélioration obtenue, et un plancher de probabilité (`min_prob`) peut conserver une part d’exploration pour chaque mode. Les gains contrefactuels des modes non sélectionnés sont estimés à partir des gains moyens observés.

## Problèmes étudiés

- **Rastrigin** : fonction multimodale, utile pour évaluer la capacité à éviter les minima locaux.
- **Rosenbrock** : vallée étroite et courbée, qui met à l’épreuve la convergence.
- **Sac à dos 0/1** : problème combinatoire encodé dans un espace continu, avec conversion des coordonnées en décisions binaires et pénalité de dépassement de capacité.

Les expériences comparent les résultats de plusieurs exécutions reproductibles (graines aléatoires), calculent des statistiques descriptives et utilisent le test apparié de Wilcoxon. Le script de sensibilité compare également plusieurs tailles d’essaim et valeurs de `min_prob`, avec correction de Holm pour les comparaisons multiples.

## Prérequis et installation

Python 3.9 ou plus récent est recommandé. Installez les bibliothèques nécessaires :

```bash
python -m pip install numpy matplotlib pygame scipy
```

`NumPy` est requis par les algorithmes et les benchmarks. `Matplotlib` sert à produire les graphiques, `Pygame` à lancer la visualisation interactive et `SciPy` est facultatif : sans lui, le test de Wilcoxon utilise une approximation de secours intégrée au projet.

## Lancer le projet

Depuis la racine du dépôt :

```bash
# Comparer PSO et RM-PSO sur les trois benchmarks
python runner.py

# Générer les graphiques de convergence et de répartition des modes
python plots.py

# Lancer les analyses de sensibilité (peut prendre un certain temps)
python sensibilite.py

# Ouvrir la visualisation interactive 2D de RM-PSO
python visualisation_2d.py
```

Les expériences de comparaison affichent les scores, les statistiques, les temps d’exécution et les p-values dans le terminal. [plots.py](plots.py) enregistre deux graphiques PNG dans le répertoire courant. [sensibilite.py](sensibilite.py) écrit ses résultats dans [sensibilite.csv](sensibilite.csv) et remplace ce fichier s’il existe déjà.

La visualisation Pygame présente une projection sur les deux premières coordonnées. Elle permet notamment de parcourir les itérations, de filtrer les particules par mode, d’afficher les trajectoires et de basculer entre Rastrigin et Rosenbrock.

## Aperçu des graphiques

Les graphiques ci-dessous sont des exemples conservés dans le dépôt. Ils peuvent être régénérés avec [plots.py](plots.py).

![Courbes de convergence comparant PSO et RM-PSO sur les benchmarks](courbes/courbes_convergence.png)

![Évolution des proportions des quatre modes de RM-PSO](courbes/evolution_modes.png)

## Structure du dépôt

| Fichier | Description |
| --- | --- |
| [pso.py](pso.py) | Implémentation du PSO de référence (`BasePSO`). |
| [pso_regret.py](pso_regret.py) | Variante hybride RM-PSO et ses quatre modes de déplacement. |
| [regret_calcul.py](regret_calcul.py) | Calcul des probabilités, gains normalisés et regrets cumulés. |
| [benchmarks.py](benchmarks.py) | Fonctions de test et instance du sac à dos 0/1. |
| [runner.py](runner.py) | Lancement des comparaisons et calcul des statistiques. |
| [sensibilite.py](sensibilite.py) | Étude de sensibilité des paramètres et export CSV. |
| [plots.py](plots.py) | Génération des graphiques comparatifs. |
| [visualisation_2d.py](visualisation_2d.py) | Studio interactif Pygame pour observer l’essaim. |
| [courbes/](courbes/) | Graphiques générés et conservés dans le dépôt. |

## Reproductibilité

Les algorithmes acceptent une graine aléatoire (`seed`) afin de rendre les exécutions reproductibles. Les expériences utilisent plusieurs graines pour comparer les distributions de résultats plutôt qu’une exécution isolée. Les valeurs de paramètres et les seuils de succès sont définis dans les scripts concernés.

> Les performances dépendent des paramètres, des graines et de l’environnement d’exécution. Il est donc préférable de relancer les expériences avant de tirer des conclusions ou de comparer des résultats.

## Auteur·rices et contexte

Projet académique réalisé dans le cadre du **Projet TJ**. Les détails et résultats complémentaires sont disponibles dans les documents de présentation et le rapport inclus dans le dépôt.