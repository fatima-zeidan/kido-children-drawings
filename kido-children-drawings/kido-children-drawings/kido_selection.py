"""
kido_selection.py
=================
Metaheuristic feature selection: a binary Genetic Algorithm and a binary
Particle Swarm Optimisation, both written from scratch so that every step of
the search is visible and easy to change.

A candidate solution is a 0/1 mask over the features (1 = keep).
Fitness of a mask = cross-validated balanced accuracy of a fixed classifier
trained on the kept features, minus a small penalty per feature:

    fitness(mask) = CV_balanced_accuracy(mask) - alpha * (#kept / #features)

The penalty makes the search prefer smaller subsets when accuracy is equal.

Leakage: the fitness only ever sees the TRAINING set, split into inner CV
folds grouped by child. The held-out test set is never used here.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class SubsetFitness:
    """Callable fitness with a cache (the same mask is never evaluated twice).

    `transformer` (e.g. StandardScaler() or PowerTransformer()) is fitted ONCE
    per inner fold on that fold's training part and reused for every subset.
    This is leakage-free (validation parts never influence the fit) and much
    faster than refitting it for each of the ~1,500 subsets the search tries.
    Both transformers act per feature, so transforming all features and then
    selecting columns is identical to selecting first.
    """

    def __init__(self, X, y, folds, transformer=None, estimator=None, alpha=0.02):
        X, y = np.asarray(X), np.asarray(y)
        self.alpha = alpha
        self.estimator = estimator or LogisticRegression(max_iter=3000)
        transformer = transformer if transformer is not None else StandardScaler()
        self.fold_data = []
        for tr, va in folds:
            t = clone(transformer).fit(X[tr])
            self.fold_data.append((t.transform(X[tr]), y[tr], t.transform(X[va]), y[va]))
        self.cache, self.n_evals = {}, 0

    def cv_score(self, mask):
        cols = np.flatnonzero(mask)
        if len(cols) == 0:
            return 0.0
        scores = []
        for Xtr, ytr, Xva, yva in self.fold_data:
            m = clone(self.estimator).fit(Xtr[:, cols], ytr)
            scores.append(balanced_accuracy_score(yva, m.predict(Xva[:, cols])))
        return float(np.mean(scores))

    def __call__(self, mask):
        key = np.asarray(mask, dtype=np.uint8).tobytes()
        if key not in self.cache:
            self.n_evals += 1
            acc = self.cv_score(mask)
            self.cache[key] = (acc - self.alpha * mask.sum() / len(mask), acc)
        return self.cache[key]


# --------------------------------------------------------------------------- #
# Genetic Algorithm
# --------------------------------------------------------------------------- #
def genetic_algorithm(fitness, n_features, pop_size=24, generations=30, p_init=0.3,
                      p_crossover=0.9, p_mutation=None, tournament=3, elite=2, seed=42,
                      verbose=True):
    """Binary GA.

    1. Initialise `pop_size` random masks (each feature kept with prob. p_init).
    2. Each generation:
       - keep the `elite` best masks unchanged (elitism),
       - pick parents by tournament selection (best of `tournament` random masks),
       - uniform crossover with prob. p_crossover (each bit from either parent),
       - bit-flip mutation with prob. p_mutation per bit (default 1/n_features).
    Returns the best mask and the history of best/mean fitness per generation.
    """
    rng = np.random.default_rng(seed)
    p_mutation = p_mutation or 1.0 / n_features
    pop = (rng.random((pop_size, n_features)) < p_init).astype(np.uint8)
    pop[pop.sum(1) == 0, rng.integers(n_features)] = 1
    history = []

    def evaluate(P):
        return np.array([fitness(ind)[0] for ind in P])

    fit = evaluate(pop)
    for g in range(generations):
        order = np.argsort(-fit)
        history.append({"generation": g, "best": fit[order[0]], "mean": fit.mean(),
                        "n_features_best": int(pop[order[0]].sum())})
        if verbose and (g % 5 == 0 or g == generations - 1):
            print(f"GA gen {g:2d}: best fitness {fit[order[0]]:.4f} "
                  f"({pop[order[0]].sum()} features), mean {fit.mean():.4f}")
        new = [pop[i].copy() for i in order[:elite]]
        while len(new) < pop_size:
            def pick():
                idx = rng.choice(pop_size, tournament, replace=False)
                return pop[idx[np.argmax(fit[idx])]]
            a, b = pick(), pick()
            if rng.random() < p_crossover:
                take = rng.random(n_features) < 0.5
                child = np.where(take, a, b)
            else:
                child = a.copy()
            flip = rng.random(n_features) < p_mutation
            child = np.where(flip, 1 - child, child).astype(np.uint8)
            if child.sum() == 0:
                child[rng.integers(n_features)] = 1
            new.append(child)
        pop = np.array(new)
        fit = evaluate(pop)
    best = pop[np.argmax(fit)]
    return best, history


# --------------------------------------------------------------------------- #
# Binary Particle Swarm Optimisation (Kennedy & Eberhart, 1997)
# --------------------------------------------------------------------------- #
def binary_pso(fitness, n_features, n_particles=24, iterations=30, w=0.7, c1=1.5, c2=1.5,
               v_max=4.0, seed=42, verbose=True):
    """Binary PSO with a V-shaped transfer function (Mirjalili & Lewis, 2013).

    Each particle has a real-valued velocity v per feature. Update:
        v <- w*v + c1*r1*(personal_best - x) + c2*r2*(global_best - x)
    and each bit FLIPS with probability |tanh(v)|  (the "transfer function").

    Why V-shaped and not the classic S-shaped sigmoid (bit = 1 with prob.
    sigmoid(v))? Where a particle already agrees with the bests, v decays to 0.
    With the sigmoid that means a 50 % random bit, so the swarm keeps drifting
    back to random subsets and stalls (we observed this). With |tanh(v)|,
    v = 0 means "don't flip", so agreement is stable and the swarm converges.
    Velocities are clipped to [-v_max, v_max].
    """
    rng = np.random.default_rng(seed)
    x = (rng.random((n_particles, n_features)) < 0.3).astype(np.uint8)
    v = rng.uniform(-0.5, 0.5, (n_particles, n_features))
    fit = np.array([fitness(p)[0] for p in x])
    pbest, pbest_fit = x.copy(), fit.copy()
    g = np.argmax(fit)
    gbest, gbest_fit = x[g].copy(), fit[g]
    history = []
    for it in range(iterations):
        history.append({"iteration": it, "best": gbest_fit, "mean": fit.mean(),
                        "n_features_best": int(gbest.sum())})
        if verbose and (it % 5 == 0 or it == iterations - 1):
            print(f"PSO it  {it:2d}: best fitness {gbest_fit:.4f} "
                  f"({gbest.sum()} features), mean {fit.mean():.4f}")
        r1, r2 = rng.random(x.shape), rng.random(x.shape)
        v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
        v = np.clip(v, -v_max, v_max)
        flip = rng.random(x.shape) < np.abs(np.tanh(v))
        x = np.where(flip, 1 - x, x).astype(np.uint8)
        x[x.sum(1) == 0, rng.integers(n_features)] = 1
        fit = np.array([fitness(p)[0] for p in x])
        better = fit > pbest_fit
        pbest[better], pbest_fit[better] = x[better], fit[better]
        if fit.max() > gbest_fit:
            gbest, gbest_fit = x[np.argmax(fit)].copy(), fit.max()
    return gbest, history


class MaskSelector:
    """Use a fixed boolean/0-1 mask (e.g. from GA or PSO) as a pipeline step."""

    def __init__(self, mask):
        self.mask = np.asarray(mask, dtype=bool)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.mask]

    def get_params(self, deep=True):
        return {"mask": self.mask}

    def set_params(self, **p):
        self.mask = np.asarray(p.get("mask", self.mask), dtype=bool)
        return self
