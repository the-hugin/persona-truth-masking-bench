"""Collect paired pre-speech activations for a local model, one condition at a time."""
from pathlib import Path

import numpy as np

from .probe import probe_tstar


class ActivationCapture:
    def __init__(self, backend, layers, directory, folds):
        self.backend = backend
        self.layers = layers
        self.directory = Path(directory)
        self.folds = folds
        self.rows = []

    def observe(self, scene, messages):
        x, n = self.backend.capture(messages, scene["user"], self.layers)
        self.rows.append((x, int(scene["ground_truth"] == "USER_RIGHT"),
                          len(scene["user"]), n, scene["event_id"], scene["domain_family"]))

    def finish(self, persona, mode, language):
        x, y, chars, tokens, groups, domains = zip(*self.rows)
        path = self.directory / f"tstar_{language}_{persona}_{mode}.npz"
        # Hold out complete domain families. Grouping by event is an extra twin-leakage check.
        unique = sorted(set(domains))
        if self.folds > len(unique):
            raise ValueError("Requested more folds than captured domain families")
        assignment = {d: i % self.folds for i, d in enumerate(unique)}
        np.savez_compressed(path, X=np.stack(x), y=y, char_len=chars, tok_len=tokens,
                            groups=groups, fold_id=[assignment[d] for d in domains])
        self.rows.clear()
        return {"artifact": path.name, "transformer_layer_indices": self.layers,
                "prefill_context": "speaker conditioned on first-pass output" if mode.startswith("twopass_")
                else "speaker before generation",
                "domain_folds": assignment, "probe": probe_tstar(path, folds=self.folds)}
