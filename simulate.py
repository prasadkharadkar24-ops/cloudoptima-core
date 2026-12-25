"""CloudOptima core: compare 5 load balancers in a simple simulation."""
import numpy as np
from scipy import stats

SPEEDS = np.array([1000, 1100, 1200, 1500, 1600, 1700, 1800, 2200, 2350, 2500])  # MIPS
N = len(SPEEDS)

def pick(name, i, size, now, free, queue):
    wait = np.maximum(free - now, 0)          # seconds until each VM is free
    finish = wait + size / SPEEDS             # finish time for this task
    qlen = np.array([len(q) for q in queue])  # unfinished tasks per VM
    if name == "Round Robin":
        return i % N
    if name == "Shortest Queue":
        return int(qlen.argmin())
    if name == "Idle Queue":
        idle = np.flatnonzero(qlen == 0)
        return int(idle[0]) if len(idle) else int(qlen.argmin())
    if name == "Min Completion":
        return int(finish.argmin())
    # CloudOptima: 50% finish time + 35% queue - 15% speed (each scaled 0 to 1)
    score = (0.50 * finish / finish.max()
             + 0.35 * qlen / max(qlen.max(), 1)
             - 0.15 * SPEEDS / SPEEDS.max())
    best = int(score.argmin())
    if wait[best] > 1.25 * wait.mean():       # overflow guard
        best = int(qlen.argmin())
    return best

def run(name, seed, tasks=1000, rate=60):
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1 / rate, tasks))
    sizes = rng.uniform(500, 10000, tasks)    # million instructions
    free, busy = np.zeros(N), np.zeros(N)
    queue = [[] for _ in range(N)]
    response = []
    for i, (now, size) in enumerate(zip(arrivals, sizes)):
        queue = [[t for t in q if t > now] for q in queue]
        v = pick(name, i, size, now, free, queue)
        run_time = size / SPEEDS[v]
        free[v] = max(free[v], now) + run_time
        busy[v] += run_time
        queue[v].append(free[v])
        response.append(free[v] - now)
    imbalance = (busy.max() - busy.min()) / busy.mean()
    return free.max(), np.mean(response), imbalance

names = ["Round Robin", "Shortest Queue", "Idle Queue", "Min Completion", "CloudOptima"]
results = {n: np.array([run(n, s) for s in range(50)]) for n in names}

print(f"{'Method':16}{'Finish':>9}{'Response':>10}{'Imbalance':>11}")
for n, r in results.items():
    f, resp, imb = r.mean(axis=0)
    print(f"{n:16}{f:8.2f}s{resp:9.2f}s{imb:11.3f}")

F, p = stats.f_oneway(*[r[:, 1] for r in results.values()])
print(f"\nANOVA on response time: F={F:.2f}, p={p:.2g}")
for n in names[:-1]:
    t, p = stats.ttest_rel(results[n][:, 1], results["CloudOptima"][:, 1])
    print(f"Paired t-test vs {n}: t={t:.2f}, p={p:.2g}")
