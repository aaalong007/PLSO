"""Original third-version L-SHADE and combined experiment search spaces, without legacy data access."""
import math
import numpy as np

SPACE = {
    'n_estimators': {'type': 'int', 'min': 50, 'max': 300},
    'max_depth': {'type': 'int', 'min': 3, 'max': 10},
    'learning_rate': {'type': 'float', 'min': 0.01, 'max': 0.3},
    'subsample': {'type': 'float', 'min': 0.5, 'max': 1.0},
    'colsample_bytree': {'type': 'float', 'min': 0.5, 'max': 1.0},
    'gamma': {'type': 'float', 'min': 0, 'max': 5},
}
SPACES = {
    'XGBoost': SPACE,
    'RF': {
        'n_estimators': {'type': 'int', 'min': 50, 'max': 300},
        'max_depth': {'type': 'int', 'min': 3, 'max': 30},
        'min_samples_split': {'type': 'int', 'min': 2, 'max': 20},
        'min_samples_leaf': {'type': 'int', 'min': 1, 'max': 10},
        'max_features': {'type': 'float', 'min': 0.3, 'max': 1.0},
        'max_samples': {'type': 'float', 'min': 0.5, 'max': 1.0},
    },
    'LightGBM': {
        'n_estimators': {'type': 'int', 'min': 50, 'max': 300},
        'max_depth': {'type': 'int', 'min': 3, 'max': 10},
        'learning_rate': {'type': 'float', 'min': 0.01, 'max': 0.3},
        'num_leaves': {'type': 'int', 'min': 7, 'max': 127},
        'min_child_samples': {'type': 'int', 'min': 5, 'max': 50},
        'colsample_bytree': {'type': 'float', 'min': 0.5, 'max': 1.0},
    },
}

def decode(vector, space):
    """Decode unit coordinates; only learning_rate uses the logarithmic scale."""
    if len(vector) != len(space):
        raise ValueError('Vector and space dimensions differ')
    params = {}
    for value, (name, spec) in zip(vector, space.items()):
        value = float(np.clip(value, 0, 1))
        low, high = spec['min'], spec['max']
        if name == 'learning_rate':
            raw = math.exp(math.log(low) + value * (math.log(high) - math.log(low)))
        else:
            raw = low + value * (high - low)
        raw = float(np.clip(raw, low, high))
        params[name] = int(math.floor(raw + 0.5)) if spec['type'] == 'int' else raw
    return params


def project_integers(vector, space):
    """Store integer dimensions at exact decoded lattice locations."""
    point = np.clip(np.asarray(vector, dtype=float), 0, 1).copy()
    if point.shape != (len(space),):
        raise ValueError('Expected one search vector')
    for j, spec in enumerate(space.values()):
        if spec['type'] == 'int':
            width = spec['max'] - spec['min']
            integer = math.floor(spec['min'] + point[j] * width + 0.5)
            point[j] = (integer - spec['min']) / width
    return point


def repair_integer_trial(parent, trial, crossed, space, rng):
    """If a selected integer coordinate rounds to its parent, move one grid step.

    Only crossed integer dimensions are repaired. Boundary steps point inward.
    No objective evaluations are made here; the repaired trial consumes one FE.
    """
    repaired = project_integers(trial, space)
    forced = 0
    for j, spec in enumerate(space.values()):
        if spec['type'] != 'int' or not crossed[j]:
            continue
        width = spec['max'] - spec['min']
        old = math.floor(spec['min'] + parent[j] * width + 0.5)
        new = math.floor(spec['min'] + repaired[j] * width + 0.5)
        if new == old:
            if old == spec['min']:
                new = old + 1
            elif old == spec['max']:
                new = old - 1
            else:
                new = old + (1 if rng.random() < 0.5 else -1)
            repaired[j] = (new - spec['min']) / width
            forced += 1
    return repaired, forced


class LogIntLSHADE:
    """Maximize a scalar objective. Exact FE cap includes initial population.

    current-to-pbest/1/bin; F Cauchy / CR normal sampling; improvement-weighted
    Lehmer means; persistent terminal CR=-1; external archive; linear NP reduction.
    No objective cache: every candidate consumes a real objective evaluation.
    """
    def __init__(self, dimension, max_evals=1530, population_size=None,
                 min_population=4, memory_size=6, p_best=0.11,
                 archive_rate=2.6, seed=42, space=None):
        self.space = SPACE if space is None else space
        if len(self.space) != dimension:
            raise ValueError('Dimension must match the search space')
        for name, spec in self.space.items():
            if spec['max'] <= spec['min']:
                raise ValueError('Every dimension needs distinct bounds')
            if name == 'learning_rate' and spec['min'] <= 0:
                raise ValueError('Log-encoded learning_rate must have a positive lower bound')
            if spec['type'] == 'int' and any(int(spec[k]) != spec[k] for k in ('min', 'max')):
                raise ValueError('Integer bounds must be integers')
        initial = 18 * dimension if population_size is None else population_size
        if dimension < 1 or min_population < 4 or initial < min_population:
            raise ValueError('Require dimension >= 1 and initial population >= min population >= 4')
        if max_evals < initial:
            raise ValueError('max_evals must cover the initial population; reduce --population for small runs')
        if memory_size < 1 or not 0 < p_best <= 1 or archive_rate <= 0:
            raise ValueError('Invalid L-SHADE memory, p-best or archive setting')
        self.dimension, self.max_evals = dimension, max_evals
        self.initial, self.minimum = initial, min_population
        self.memory_size, self.p_best, self.archive_rate = memory_size, p_best, archive_rate
        self.seed = seed

    @staticmethod
    def update_memory(memory_f, memory_cr, index, successful_f, successful_cr, gains):
        if not gains:
            return index
        weights = np.asarray(gains, dtype=float)
        weights /= weights.sum()
        sf, scr = np.asarray(successful_f), np.asarray(successful_cr)
        memory_f[index] = np.sum(weights * sf * sf) / np.sum(weights * sf)
        if memory_cr[index] == -1 or np.max(scr) == 0:
            memory_cr[index] = -1
        else:
            memory_cr[index] = np.sum(weights * scr * scr) / np.sum(weights * scr)
        return (index + 1) % len(memory_f)

    def optimize(self, objective, generation_callback=None):
        rng = np.random.default_rng(self.seed)
        population = rng.random((self.initial, self.dimension))
        # Uniform sampling over legal integer values avoids rounded endpoint bias.
        for j, spec in enumerate(self.space.values()):
            if spec['type'] == 'int':
                integers = rng.integers(spec['min'], spec['max'] + 1, size=self.initial)
                population[:, j] = (integers - spec['min']) / (spec['max'] - spec['min'])
        fitness = np.empty(self.initial)
        self.integer_min_steps = 0
        self.n_evals = 0
        self.best_score = -np.inf
        self.best_vector = None
        self.convergence_history = []
        self.generation_history = []
        memory_f = np.full(self.memory_size, 0.5)
        memory_cr = np.full(self.memory_size, 0.5)
        memory_index = 0
        archive = np.empty((0, self.dimension))

        def evaluate(vector):
            score = float(objective(vector))
            if not np.isfinite(score):
                raise ValueError('L-SHADE objective returned a non-finite score')
            self.n_evals += 1
            if score > self.best_score:
                self.best_score, self.best_vector = score, vector.copy()
            self.convergence_history.append(self.best_score)
            return score

        def record(generation):
            state = {'generation': generation, 'n_evaluations': self.n_evals,
                     'population_size': len(population), 'archive_size': len(archive), 'integer_min_steps': self.integer_min_steps,
                     'best_score': self.best_score, 'memory_f': memory_f.tolist(),
                     'memory_cr': memory_cr.tolist()}
            self.generation_history.append(state)
            if generation_callback is not None:
                generation_callback(state)

        for i in range(self.initial):
            fitness[i] = evaluate(population[i])
        record(0)
        generation = 0
        while self.n_evals < self.max_evals:
            generation += 1
            size = len(population)
            ranked = np.argsort(-fitness, kind='stable')
            p_count = min(size, max(2, int(math.floor(size * self.p_best + 0.5))))
            pool = np.concatenate((population, archive), axis=0)
            # Generate all trials from the same parent generation and archive.
            trials, factors, crossovers = [], [], []
            count = min(size, self.max_evals - self.n_evals)
            for i in range(count):
                slot = int(rng.integers(self.memory_size))
                cr = 0.0 if memory_cr[slot] == -1 else float(np.clip(rng.normal(memory_cr[slot], 0.1), 0, 1))
                factor = -1.0
                while factor <= 0:
                    factor = memory_f[slot] + 0.1 * rng.standard_cauchy()
                factor = min(float(factor), 1.0)
                pbest = int(rng.choice(ranked[:p_count]))
                r1 = int(rng.integers(size))
                while r1 == i:
                    r1 = int(rng.integers(size))
                r2 = int(rng.integers(len(pool)))
                while r2 == i or r2 == r1:
                    r2 = int(rng.integers(len(pool)))
                parent = population[i]
                mutant = parent + factor * (population[pbest] - parent) + factor * (population[r1] - pool[r2])
                mutant = np.where(mutant < 0, parent / 2, mutant)
                mutant = np.where(mutant > 1, (parent + 1) / 2, mutant)
                cross = rng.random(self.dimension) < cr
                cross[int(rng.integers(self.dimension))] = True
                trial, forced = repair_integer_trial(
                    parent, np.where(cross, mutant, parent), cross, self.space, rng)
                self.integer_min_steps += forced
                trials.append(trial)
                factors.append(factor)
                crossovers.append(cr)

            successful_f, successful_cr, gains = [], [], []
            for i, trial in enumerate(trials):
                score = evaluate(trial)
                if score > fitness[i]:
                    archive = np.vstack((archive, population[i].copy()))
                    cap = max(1, int(math.floor(self.archive_rate * size + 0.5)))
                    if len(archive) > cap:
                        archive = archive[rng.choice(len(archive), cap, replace=False)]
                    successful_f.append(factors[i])
                    successful_cr.append(crossovers[i])
                    gains.append(score - fitness[i])
                if score >= fitness[i]:
                    population[i], fitness[i] = trial, score
            memory_index = self.update_memory(memory_f, memory_cr, memory_index,
                                              successful_f, successful_cr, gains)
            target = max(self.minimum, int(math.floor(
                self.initial + (self.minimum - self.initial) * self.n_evals / self.max_evals + 0.5)))
            if target < size:
                keep = np.argsort(-fitness, kind='stable')[:target]
                population, fitness = population[keep], fitness[keep]
            cap = max(1, int(math.floor(self.archive_rate * len(population) + 0.5)))
            if len(archive) > cap:
                archive = archive[rng.choice(len(archive), cap, replace=False)]
            record(generation)
        self.population, self.fitness = population, fitness
        self.memory_f, self.memory_cr = memory_f, memory_cr
        return self.best_vector.copy(), self.best_score
