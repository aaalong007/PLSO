"""PROSAIL lookup table for the Landsat 8 OLI water proxy."""
from pathlib import Path
import argparse
import hashlib
import json
import urllib.request
import numpy as np
from scipy.stats import qmc

CONFIG = Path(__file__).resolve().parent / "config"
P = json.loads((CONFIG / "PROSAIL.json").read_text())
NAMES = list(P["bounds"])


def responses(folder, download=False):
    folder = Path(folder)
    if download:
        folder.mkdir(parents=True, exist_ok=True)
    curves = []
    for entry in json.loads((CONFIG / "OLI.json").read_text()):
        path = folder / entry["file"]
        if download and not path.exists():
            with urllib.request.urlopen(entry["url"], timeout=45) as r:
                raw = r.read()
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError(f"Unexpected response file for {path.name}")
            path.write_bytes(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Check the original unmodified OLI response file {path.name}")
        x = np.loadtxt(path, skiprows=4)
        nm = 1e7 / x[:, 0]
        order = np.argsort(nm)
        w = np.interp(np.arange(400, 2501), nm[order], x[order, 1], left=0, right=0)
        w[[0, -1]] *= 0.5
        curves.append(w / w.sum())
    return np.asarray(curves)


def parameters(fraction="40", power=14):
    if not 6 <= power <= 14:
        raise ValueError("Use a Sobol power between 6 and 14")
    n = 2**power
    a, b = np.array(list(P["bounds"].values())).T
    x = a + (b - a) * qmc.Sobol(len(a), scramble=True, seed=2021).random_base2(power)
    j = NAMES.index("rsoil")
    dark = x.copy()
    dark[:, j] = 0.5 * (x[:, j] - 0.5)
    count = round(n * {"33.3": 1/3, "40": 0.2, "50": 0}[fraction])
    if count:
        rng = np.random.default_rng(42)
        strata = np.argsort(dark[:, j]).reshape(64, -1)
        ids = np.sort(np.concatenate([
            rng.permutation(s)[:(i+1)*count//64 - i*count//64]
            for i, s in enumerate(strata)
        ]))
        repl = 0.5 + (np.arange(count) + rng.random(count)) / count
        rng.shuffle(repl)
        dark[ids, j] = repl
    return np.vstack([x, dark])


def simulate(params, curves):
    import prosail
    for row in params:
        kw = dict(P["fixed"], **dict(zip(NAMES, row)))
        yield curves @ prosail.run_prosail(**kw, prospect_version=P["prospect_version"])


def build(folder, output, fraction="40", power=14, download=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    curves = responses(folder, download)
    par = parameters(fraction, power)
    bands = np.asarray(list(simulate(par, curves)))
    if not np.isfinite(bands).all():
        raise ValueError("Invalid simulated spectra")
    sigma = 0.02 + 0.05 * np.median(bands[:2**power], axis=0)
    water = par[:, NAMES.index("lai")] * par[:, NAMES.index("cw")] * 10000
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez_compressed(f, water=water, bands=bands, sigma=sigma,
                            fraction=fraction, power=power)
    print("LUT written:", len(par), "spectra. Band scales:", sigma)


def invert(observed, path):
    with np.load(path, allow_pickle=False) as lut:
        b, s, w = lut["bands"], lut["sigma"], lut["water"]
    if b.shape != (len(w), 7) or len(b) < 32 or s.shape != (7,) or not (s > 0).all():
        raise ValueError("Invalid LUT")
    if not np.isfinite(observed).all() or not all(np.isfinite(t).all() for t in (b, s, w)):
        raise ValueError("Non-finite reflectance or LUT values")
    out = []
    for row in observed:
        d = np.sum(((b-row)/s)**2, axis=1)
        ids = np.argsort(d, kind="stable")[:32]
        weights = np.exp(-0.5*(d[ids]-d[ids[0]]))
        out.append(np.dot(weights/weights.sum(), w[ids]))
    return np.asarray(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--responses", default="local/oli")
    p.add_argument("--download", action="store_true", help="Download seven public response curves")
    p.add_argument("--out", required=True)
    p.add_argument("--fraction", choices=["33.3", "40", "50"], default="40")
    p.add_argument("--power", type=int, default=14)
    a = p.parse_args()
    build(a.responses, a.out, a.fraction, a.power, a.download)
