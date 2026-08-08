"""Compact per-eval line from a train_*_sac.py log.jsonl stream."""
import sys, json
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        r = json.loads(line)
    except Exception:
        continue
    ep = r.get("episode")
    if ep is None:
        continue
    R = r.get("eval_reward")
    dW = r.get("eval_dW_cost")
    bcD = r.get("eval_bc_dist_pdn")
    bcT = r.get("eval_bc_dist_tn")
    cl = r.get("critic_loss")
    qm = r.get("q_min_avg")
    a = r.get("alpha_pdn")
    rng = r.get("rounds")
    print("ep%3d R=%9.0f dW=%+8.0f bcD=%s/%s closs=%s qmin=%s a=%s rnd=%s"
          % (ep, R if R is not None else float("nan"),
             dW if dW is not None else float("nan"), bcD, bcT, cl, qm, a, rng),
          flush=True)
