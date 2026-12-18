"""Constants and small, dependency-light utilities shared by every v2 stage."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

# Material classes (KoreaGeoTechDB LTYP, source definitions), ordered from soft to hard; OT last.
LTYPES = ('F', 'AS', 'CS', 'WS', 'WR', 'SR', 'MR', 'HR', 'OT')
NCLASS = len(LTYPES)
ROCK = ('SR', 'MR', 'HR')
ROCK_IDX = tuple(LTYPES.index(c) for c in ROCK)
# Engineering groups used for secondary metrics: fill / soil / weathered rock / rock / other.
GROUPS = ('fill', 'soil', 'weathered_rock', 'rock', 'other')
GROUP_OF = np.array([0, 1, 1, 1, 2, 3, 3, 3, 4], dtype=np.int64)
# Stiffness order used by the layer-correlation baseline (OT gets the middle rank).
STIFFNESS = np.array([0, 1, 1, 2, 3, 4, 5, 6, 3], dtype=np.float64)

DZ = 0.5                       # bin size in metres
NBIN = 80                      # bins covering 0-40 m below the collar
DMAX = DZ * NBIN
CENTRES = (np.arange(NBIN) + 0.5) * DZ
SPT_CAP = 50                   # refusal / censoring value for SPT-N
LOG_SPT_CAP = float(np.log1p(SPT_CAP))

# Prediction-task geometry (protocol section 3).
K_CONTEXT = 16                 # visible boreholes per query
K_CANDIDATES = 64              # stored nearest candidates, filtered later by thinning radius
R_CONTEXT = 1000.0             # metres
MIN_SEP = 1.0                  # context holes closer than this to the query are excluded
BRACKET_RADIUS = 300.0         # bracketed if own-project visible holes on both sides within this
MAX_QUERIES_PER_PROJECT = 8
THIN_RADII = (0.0, 50.0, 100.0, 200.0)
TRAIN_THIN_RADII = (0.0, 25.0, 50.0, 100.0, 200.0, 400.0)
DUPLICATE_RADIUS = 5.0         # test sites this close to a development site are dropped

ROLE_NAMES = ('train', 'val', 'cal', 'devtest')
ROLE_FRACTIONS = (0.84, 0.08, 0.04, 0.04)
TEST_ROLE = 4


def save_json(path, obj):
    """Atomic JSON write that refuses NaN/inf."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_default, allow_nan=False))
    os.replace(tmp, path)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes):
    return hashlib.sha256(data).hexdigest()


def save_npz(path, **arrays):
    """Uncompressed npz written atomically; object arrays are refused (no pickle)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for k, v in arrays.items():
        if np.asarray(v).dtype == object:
            raise TypeError(f'object array {k} would need pickle')
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def seal(folder, summary=None, extra=None):
    """Write manifest.json with SHA-256 of every file below `folder`; return the manifest digest."""
    folder = Path(folder)
    files = {}
    for p in sorted(folder.rglob('*')):
        if p.is_file() and p.name != 'manifest.json':
            files[str(p.relative_to(folder))] = sha256_file(p)
    manifest = dict(files=files, summary=summary or {}, **(extra or {}))
    save_json(folder / 'manifest.json', manifest)
    return sha256_file(folder / 'manifest.json')


def verify(folder, digest=None):
    """Re-hash a sealed folder. Raises if any file differs or the manifest digest does not match."""
    folder = Path(folder)
    m = folder / 'manifest.json'
    if digest is not None and sha256_file(m) != digest:
        raise ValueError(f'manifest digest mismatch for {folder}')
    manifest = json.loads(m.read_text())
    for rel, h in manifest['files'].items():
        if sha256_file(folder / rel) != h:
            raise ValueError(f'file changed after sealing: {folder / rel}')
    return manifest
