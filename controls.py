import numpy as np
import policy
from selection_v14 import digest as key, assess, frontier

def check(value, why):
    if not value:
        raise ValueError(why)

def valid(mask, n, k):
    a = np.asarray(mask)
    check(a.ndim == 1 and a.dtype.kind in "iu" and 0 < k < n and len(a) == len(np.unique(a)) == k
          and a.min() >= 0 and a.max() < n, "Invalid selection or size")
    return np.sort(a)


def random_sample(n, k, seed):
    return valid(np.random.default_rng(seed).choice(n, size=k, replace=False), n, k)


def distance_filter(X, k):
    """Farthest-first Euclidean coverage on standardized non-coordinate predictors."""
    n = len(X)
    check(0 < k < n and X.shape[1] and np.isfinite(X).all(), "Bad distance inputs")
    # Stable row order breaks ties; keep separate mask for duplicate spectra.
    norms = np.sum(X * X, axis=1)
    j = int(np.argmin(np.sum((X - np.median(X, axis=0))**2, axis=1)))
    d = np.full(n, np.inf)
    for _ in range(k):
        d = np.minimum(d, np.maximum(0., norms + norms[j] - 2 * (X @ X[j])))
        d[j] = -np.inf
        j = int(np.argmax(d))
    return valid(np.flatnonzero(d < 0), n, k)


def draw(rng, phase):
    """Independent random draw over the V14 operation vocabulary, no score feedback."""
    coarse = phase == "coarse"
    ops = []
    depth = int(rng.integers(1, 4) if coarse else rng.integers(2, 7))
    for i in range(depth):
        counts = (5, 10, 20) if coarse or i == 0 else (1, 2, 3, 5)
        ops.append(dict(action=str(rng.choice(["add","delete","swap"])),
                        group=int(rng.integers(6)), count=int(rng.choice(counts)),
                        rank=str(rng.choice(["typical","atypical","diverse","redundant"])),
                        offset=int(rng.integers(3))))
    return {"start_fraction":float(rng.choice([.4,.6,.8,.9,.95,1.])), "operations":ops}


def shortlist(history, frontier):
    ranked = sorted(history, key=lambda h:tuple(h["score"]["rank"]), reverse=True)
    result = {}
    for row in ranked[:3] + frontier(history) + ranked:
        result.setdefault(row["spec"]["id"], row["spec"])
        if len(result) == 5:
            return list(result.values())
    raise ValueError("Incomplete shortlist")



def repair(ctx, original, k, seed):
    """Random priorities within each training fold. Preserve V14 group and tier minima."""
    order = np.random.default_rng(seed).permutation(ctx.n)
    chosen = np.isin(order,original)
    order = np.r_[order[chosen],order[~chosen]]
    mask = np.zeros(ctx.n,dtype=bool)
    for g in np.unique(ctx.groups):
        group = order[ctx.groups[order]==g]
        need = int(np.ceil(ctx.coverage_factor*k/ctx.n*len(group)-1e-12))
        mask[group[:need]] = True
    for t in np.unique(ctx.tiers):
        tier = order[ctx.tiers[order]==t]
        need = min(2,len(tier))-int(mask[tier].sum())
        if need>0:
            mask[tier[~mask[tier]][:need]] = True
    remaining = k-int(mask.sum())
    check(remaining>=0,'A2 quota cannot meet coverage requirements')
    mask[order[~mask[order]][:remaining]] = True
    idx = valid(np.flatnonzero(mask),ctx.n,k)
    ctx.check(idx)
    return idx


def subset(f, spec, k, cols):
    n = len(f.train_rows)
    if spec['method']=='random':
        return random_sample(n,k,spec['seed'])
    if spec['method']=='distance':
        return distance_filter(f.X_train[:,cols],k)
    check(spec['method']=='search','Unknown method')
    return repair(f.context,f.context.execute(spec['policy']),k,spec['repair_seed'])


class Matched(policy.Engine):
    def masks(self,spec):
        if spec is None:
            return [np.arange(len(f.train_rows)) for f in self.folds]
        token = key(spec)
        if token not in self.memo:
            self.memo[token] = [subset(f,spec,k,self.cols)
                                for f,k in zip(self.folds,self.targets,strict=True)]
        return self.memo[token]

    def selected(self,spec):
        out = []
        for f,idx,k in zip(self.folds,self.masks(spec),self.targets,strict=True):
            idx = valid(idx,len(f.train_rows),k)
            ids = f.train_rows[idx].tolist()
            check(set(ids).isdisjoint(f.valid_rows),'Validation ID entered control')
            out.append(ids)
        return out



def candidates(search, seed, budget, coarse):
    rng=np.random.default_rng(seed)
    items=[];seen=set()
    for _ in range(10000):
        phase='coarse' if len(items)<coarse else 'fine'
        spec=dict(method='search',phase=phase,policy=draw(rng,phase),
                  repair_seed=int(rng.integers(2**31)),id=f'RS{len(items)+1:02d}')
        try:token=key(search.selected(spec))
        except ValueError:continue
        if token in seen:continue
        seen.add(token);items.append(spec)
        if len(items)==budget:return items
    raise ValueError('Insufficient distinct masks')

