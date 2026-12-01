"""Stable named streams: independent of execution order and policy draw counts."""

import hashlib
import numpy as np


def rng(master_seed, split, path_id, source):
    tag = f"harvest-v1|{split}|{path_id}|{source}".encode()
    words = np.frombuffer(hashlib.sha256(tag).digest(), dtype="<u4").tolist()
    return np.random.default_rng(np.random.SeedSequence([int(master_seed), *words]))
