"""Self-improvement loop: find failing probes -> propose rank-one edit -> eval gate -> keep or roll back."""
from .model import K, enc, next_token
from .train import accuracy, make_data, add_task
from .edit import rank_one_edit, key_cov_inv


def first_error(p, probe, task=add_task):
    """Teacher-forced walk over the true answer; return (ctx, true_token) of first wrong step, or None."""
    prompt, answer = task(*probe)
    s = enc("\n" * K + prompt + answer + "\n")
    for i in range(K + len(prompt) - 1, len(s)):  # from the last prompt character on
        if next_token(p, s[i - K:i]) != s[i]:
            return s[i - K:i], s[i]
    return None


def improve(p, pairs, max_rounds=200, margin=1.0, max_regress=0.0, log=True, task=add_task):
    """pairs: list of probe tuples. Returns (params, n_kept, n_rolled_back)."""
    ev = lambda q: {"target": 0, "general": accuracy(q, pairs, task)}
    accepted = rejected = 0
    X, _ = make_data(pairs, task=task)
    for _ in range(max_rounds):
        fails = [x for x in pairs if first_error(p, x, task)]
        if not fails:
            break
        progress = False
        for x in fails:
            err = first_error(p, x, task)
            if err is None:  # already fixed by an earlier edit this round
                continue
            ctx, tgt = err
            q = rank_one_edit(p, ctx, tgt, margin, key_cov_inv(p, X))
            fixed = first_error(q, x, task) != (ctx, tgt)
            base = ev(p)["general"]
            new = ev(q)["general"]
            ok = fixed and new >= base - max_regress
            if ok:
                p, accepted, progress = q, accepted + 1, True
            else:
                rejected += 1
            if log:
                print(f"  edit {task(*x)[0]} {'KEEP' if ok else 'ROLLBACK'}  acc {base:.2f}->{new:.2f}")
        if not progress:
            break
    return p, accepted, rejected
