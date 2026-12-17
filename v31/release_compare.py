"""Summarize matched seed and corpus-scale runs without changing the release checkpoint."""
import argparse
import json
import numpy as np
import torch
from release_train import ROOT, OUT, UNSEEN, bank, encode, label, main as train
from export import arrays, inference


def measure(path):
    cp = torch.load(path / "deploy.pt", weights_only=True, map_location="cpu")
    metrics = json.loads((path / "metrics.json").read_text())
    weights = arrays(cp)
    operation = direction = directional = exact = 0
    panel = bank(UNSEEN)
    for text, tag in panel:
        op, rev, _ = label(tag)
        scores = inference([i for i in encode(text, cp["vocab"]) if i], weights, True)
        op_ok = np.argmax(scores[:8]) == op
        directed = op in (1, 3, 4)
        dir_ok = not directed or np.argmax(scores[8:10]) == rev
        directional += directed
        operation += int(op_ok)
        direction += int(directed and dir_ok)
        exact += int(op_ok and dir_ok and scores[11] > scores[10])
    return dict(seed=cp["meta"]["seed"], supervised_records=metrics.get("supervised_used", metrics["supervised"]),
                trusted_before_specialization=dict(metrics["stages"])["supervised-7"],
                trusted_integer=metrics.get("integer_trusted", 131), reserved_raw_operation=operation,
                reserved_raw_direction=direction, reserved_raw_exact=exact,
                reserved_cases=len(panel), directional_cases=directional)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    runs = [("supervised-16k", False, 451, "matched-small", True),
            ("supervised-451", False, 451, "matched-large", False)]
    for seed in (336, 922):
        for pretrain in (False, True):
            name = f'{"masked" if pretrain else "supervised"}-{seed}'
            runs.append((name, pretrain, seed, name, False))
    results = {"masked-451": measure(OUT)}
    for name, pretrain, seed, folder, small in runs:
        path = ROOT / "tools-local" / folder
        if args.train:
            train(pretrain, seed, path, small)
        results[name] = measure(path)
    (OUT / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
