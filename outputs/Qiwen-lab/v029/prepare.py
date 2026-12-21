"""Lock thresholds before scoring held-out families. Export only unlabeled pairs."""

from pathlib import Path
import sys
import numpy as np
from measure import read, write, sha, worker
from stimuli import cases
from recall import associate, similarities, LAYERS

KINDS = ["fresh", "foil", "yes", "no", "far"]
SCENES = list(cases())
QUERIES = [q for _, _, qs in SCENES for q in qs.values()]
FAMILY = np.repeat(np.arange(24), 5)
DEV = FAMILY % 3 == 0
POS = np.isin(np.arange(120) % 5, [0, 2])
SEED = 290129


def mapping():
    data = read("../v028/first/episodes.json")
    ids = []
    for name, original, qs in SCENES:
        (idx,) = [
            i
            for i, s in enumerate(data["train"])
            if s.endswith(name + "」。" + original)
        ]
        assert list(qs) == KINDS
        ids.append(idx)
    result = np.array(
        [[trial["lessons"][i][1] for i in ids] for trial in data["trials"]]
    )
    assert np.all(np.sort(result) == np.arange(24))
    return result


def signals(folder):
    for kind in ["query", "teach"]:
        assert sha(folder / (kind + ".npz")) == read(folder / (kind + ".json"))["sha"]
    with np.load(folder / "query.npz") as q, np.load(folder / "teach.npz") as t:
        sim = similarities(t["pool"], q["pool"])
        logits = q["logits"]
    slots = mapping()
    inv = np.argsort(slots, axis=1)
    by_slot = np.stack([sim[:, :, v] for v in inv], axis=1)
    reps = np.arange(len(slots))[:, None]
    truth = slots[:, FAMILY]
    variants, top = associate(logits, by_slot)
    noisy, ntop = associate(
        logits + np.random.default_rng(SEED).gumbel(size=logits.shape), by_slot
    )
    return variants, noisy, top, ntop, truth, inv


def tune(pred, score, truth, mode):
    # Only calibration families enter this function.
    choices = (
        np.unique(
            np.r_[
                0.0,
                score.astype(float).ravel(),
                np.nextafter(float(score.max()), np.inf),
            ]
        )
        if mode == "gap"
        else np.arange(-100, 102) / 100
    )
    best = None
    for cut in choices:
        accept = score.astype(float) >= cut
        hit = int((accept[:, POS[DEV]] & (pred == truth)[:, POS[DEV]]).sum())
        fp = int(accept[:, ~POS[DEV]].sum())
        key = (hit * 3 - fp * 2, -fp, float(cut))
        if best is None or key > best[0]:
            best = (key, dict(cut=float(cut), hits=hit, errors=fp))
    return best[1]


def select(variants, truth):
    settings = {
        k: tune(p[:, DEV], s[:, DEV], truth[:, DEV], k)
        for k, (p, s) in variants.items()
    }

    def rank(k):
        x = settings[k]
        return (3 * x["hits"] - 2 * x["errors"], -x["errors"])

    chosen = {
        name: max([f"{name}{i}" for i in LAYERS], key=rank)
        for name in ["hybrid", "nearest"]
    }
    return dict(settings=settings, chosen=chosen, seed=SEED)


def pairs_for(variants, noisy, inv, chosen):
    # Compute the union also for ablations with gates off. No gold candidate is appended.
    pairs = set()
    for preds in [
        variants[chosen["hybrid"]][0],
        noisy[chosen["hybrid"]][0],
        variants[chosen["nearest"]][0],
    ]:
        for r, q in np.ndindex(preds.shape):
            pairs.add((SCENES[inv[r, preds[r, q]]][1], QUERIES[q]))
    return sorted(pairs)


def main(folder):
    assert not (folder / "lock.json").exists()
    variants, noisy, _, _, truth, inv = signals(folder)
    config = select(variants, truth)
    pairs = pairs_for(variants, noisy, inv, config["chosen"])
    write(folder / "pairs.json", pairs)
    write(
        folder / "lock.json",
        dict(
            **config,
            files={
                str(p): sha(p)
                for p in [
                    "recall.py",
                    "prepare.py",
                    folder / "pairs.json",
                    folder / "inputs.json",
                    folder / "teach.json",
                    folder / "query.json",
                ]
            },
        ),
    )
    print(config, flush=True)
    worker("check", pairs, folder)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
