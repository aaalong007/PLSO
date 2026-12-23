"""Shared selection context and serialization utilities."""
import hashlib
import json
from pathlib import Path

import numpy as np
import v4_core as core

MODELS = ('RF', 'XGBoost', 'LightGBM')
GROUPS = ['AGB_low_typical', 'AGB_low_atypical', 'AGB_middle_typical',
          'AGB_middle_atypical', 'AGB_high_typical', 'AGB_high_atypical']


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    """Atomic checkpoint replacement; never contains API credentials."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)



def parallel(worker, devices, jobs):
    return worker(list(MODELS), jobs)

def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def fixed_parameters(args, devices):
    def worker(names, jobs):
        # JSON round-trip makes numpy scalar/default values consistent on resume.
        return {name: clean(core.make_regressor(name, jobs, devices, 100, args.seed).get_params())
                for name in names}
    return json.loads(json.dumps(parallel(worker, devices, args.n_jobs), default=str))


class Context:
    """Only the current training rows enter grouping, distances and selection."""
    def __init__(self, X, y, rows, feature_indices, min_group_size=8, min_keep=.25, coverage_factor=.5):
        self.X, self.y, self.rows = np.asarray(X), np.asarray(y), np.asarray(rows, dtype=int)
        self.n = len(y)
        if self.n < 12 or len(self.X) != self.n or len(self.rows) != self.n:
            raise ValueError('At least 12 training rows are required')
        self.edges = core.agb_boundaries(self.y)
        self.tiers = np.searchsorted(self.edges, self.y, side='right')
        spectral = self.X[:, feature_indices]
        if spectral.shape[1] == 0:
            raise ValueError('No spectral columns for selection')
        self.groups = 2 * self.tiers.copy()
        self.distance = np.zeros(self.n)
        for tier in np.unique(self.tiers):
            idx = np.flatnonzero(self.tiers == tier)
            d = np.linalg.norm(spectral[idx] - np.median(spectral[idx], axis=0), axis=1)
            self.distance[idx] = d / np.sqrt(spectral.shape[1])
            if len(idx) >= 2 * min_group_size:
                far = idx[np.argsort(d, kind='stable')[len(idx) // 2:]]
                self.groups[far] += 1
        norms = np.sum(spectral * spectral, axis=1)
        sq = (norms[:, None] + norms[None, :] - 2 * spectral @ spectral.T) / spectral.shape[1]
        self.pair = np.sqrt(np.maximum(sq, 0))
        self.minimum = max(int(np.ceil(min_keep * self.n)), 2 * len(np.unique(self.tiers)))
        if not 0 < coverage_factor <= 1:
            raise ValueError('Invalid coverage factor')
        self.coverage_factor = coverage_factor

    def describe(self, mask=None):
        mask = np.arange(self.n) if mask is None else np.asarray(mask)
        return {'pool_count': self.n, 'selected_count': len(mask),
                'coverage_factor': self.coverage_factor,
                'groups': [{'id': g, 'name': GROUPS[g], 'pool_count': int(np.sum(self.groups == g)),
                            'selected_count': int(np.sum(self.groups[mask] == g)),
                            'required_count': int(np.ceil(self.coverage_factor * len(mask) / self.n * np.sum(self.groups == g) - 1e-12))}
                           for g in range(6)]}

    def initial(self, fraction):
        if fraction == 1:
            return np.arange(self.n)
        chosen = []
        # Proportional allocation plus farthest-first coverage within each semantic group.
        for group in range(6):
            idx = np.flatnonzero(self.groups == group)
            if not len(idx):
                continue
            k = max(1, int(round(len(idx) * fraction)))
            first = int(idx[np.argmin(self.distance[idx])])
            local = [first]
            while len(local) < k:
                remaining = np.setdiff1d(idx, local)
                novelty = np.min(self.pair[np.ix_(remaining, local)], axis=1)
                local.append(int(remaining[np.argmax(novelty)]))
            chosen.extend(local)
        result = np.array(sorted(chosen), dtype=int)
        for tier in np.unique(self.tiers):
            need = min(2, np.sum(self.tiers == tier)) - np.sum(self.tiers[result] == tier)
            if need > 0:
                candidates = np.setdiff1d(np.flatnonzero(self.tiers == tier), result)
                result = np.union1d(result, candidates[:need])
        self.check(result)
        return result

    def check(self, mask):
        if len(mask) < self.minimum or len(np.unique(mask)) != len(mask):
            raise ValueError('Invalid cardinality/duplicate sample IDs')
        if len(mask) and (min(mask) < 0 or max(mask) >= self.n):
            raise ValueError('Selection outside training pool')
        for tier in np.unique(self.tiers):
            if np.sum(self.tiers[mask] == tier) < min(2, np.sum(self.tiers == tier)):
                raise ValueError('Selection loses AGB-tier coverage')
        for group in range(6):
            count = int(np.sum(self.groups == group))
            required = int(np.ceil(self.coverage_factor * len(mask) / self.n * count - 1e-12))
            if np.sum(self.groups[mask] == group) < required:
                raise ValueError('Selection loses semantic-group coverage: ' + GROUPS[group])

    def admissible(self, mask):
        try:
            self.check(mask)
            return True
        except ValueError:
            return False

    def ordered(self, available, selected, rank, deleting):
        available = np.asarray(sorted(available), dtype=int)
        if not len(available):
            return available
        if rank in ('typical', 'atypical'):
            scores = self.distance[available] * (1 if rank == 'typical' else -1)
        elif deleting:
            distances = self.pair[np.ix_(available, selected)].copy()
            distances[available[:, None] == selected[None, :]] = np.inf
            nearest = np.min(distances, axis=1)
            scores = nearest if rank == 'redundant' else -nearest
        else:
            nearest = np.min(self.pair[np.ix_(available, selected)], axis=1)
            scores = -nearest if rank == 'diverse' else nearest
        return available[np.argsort(scores, kind='stable')]
