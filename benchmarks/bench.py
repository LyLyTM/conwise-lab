"""Print the census tables for conwise-lab (exact Fraction arithmetic)."""
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from conwise_lab import (  # noqa: E402
    abstract_arithmetic, alpha_assignment_census, alpha_grid_regret,
    alpha_selection_census, alpha_star_shots, allocation_census,
    blend_error, cached_cost, effective_k, ensemble_var, grad_census,
    grid_size, optimal_alpha, selection_census, subset_census,
)


def show(title):
    print(f"\n== {title} ==")


show("1. Optimal blend alpha* = B/(B+V), error at optimum vs endpoints")
for bias2, var in [(F(1, 4), F(1, 4)), (F(1, 4), F(1)), (F(1), F(1, 4)),
                   (F(1, 16), F(1, 2)), (F(1, 2), F(1, 16))]:
    a = optimal_alpha(bias2, var)
    print(f"B={bias2} V={var}: alpha*={a} err*={blend_error(bias2, var, a)} "
          f"err(0)={blend_error(bias2, var, F(0))} "
          f"err(1)={blend_error(bias2, var, F(1))} "
          f"grid1/8 regret={alpha_grid_regret(bias2, var)}")

show("2. Ensemble variance floor: Var/sigma^2 by rho and k")
for rho in [F(0), F(1, 4), F(1, 2), F(3, 4), F(9, 10)]:
    row = " ".join(f"k={k}:{ensemble_var(F(1), rho, k)}"
                   f"(eff {effective_k(rho, k)})" for k in [1, 2, 4, 8, 32])
    print(f"rho={rho}: {row}")

show("3. alpha* vs shots (B=1/4, V1=1), single vs ensemble k=16 rho=1/2")
for shots in [1, 2, 4, 8, 16]:
    single = alpha_star_shots(F(1, 4), F(1), shots)
    ens = alpha_star_shots(F(1, 4), F(1), shots, rho=F(1, 2), k=16)
    print(f"shots={shots}: alpha*_single={single} alpha*_ens={ens}")

show("4. Grid census + cached-feature cost (extract=10, fit=1 per config)")
axes = [4, 3, 3, 3, 2]
n = grid_size(axes)
cached, naive = cached_cost(n, F(10), F(1))
print(f"axes={axes} configs={n} cached={cached} naive={naive} "
      f"ratio={naive / cached}")
for extract in [F(1), F(10), F(100)]:
    c, nv = cached_cost(n, extract, F(1))
    print(f"extract={extract}: cached={c} naive={nv} ratio={nv / c}")

show("5. Winner's curse: 4 configs, true accs 3/5..3/4, val n trials")
accs = [F(3, 5), F(13, 20), F(7, 10), F(3, 4)]
for n_val in [4, 8, 16]:
    e_true, e_val = selection_census(accs, n_val)
    print(f"n_val={n_val}: E[true of pick]={e_true} (~{float(e_true):.4f}) "
          f"E[val of pick]={e_val} (~{float(e_val):.4f}) "
          f"best true={max(accs)} mean true={sum(accs) / len(accs)}")

show("6. Noisy validation choice of alpha (B=V=1/4, grid 0..1 step 1/4)")
alphas = [F(i, 4) for i in range(5)]
for noise in [F(1, 64), F(1, 32), F(1, 16), F(1, 8)]:
    e_err, p_opt = alpha_selection_census(F(1, 4), F(1, 4), alphas, noise)
    print(f"noise=+-{noise}: E[err of pick]={e_err} (~{float(e_err):.5f}) "
          f"P(pick optimal)={p_opt} oracle err={F(1, 8)}")

show("7. Subset ensemble census: 8 configs, errors 1/10.. , decorrelation bonus")
errors = [F(10 + i, 100) for i in range(8)]
for bonus in [F(0), F(1, 50), F(1, 20), F(1, 10)]:
    best, by_size, greedy, all_err = subset_census(errors, bonus)
    print(f"bonus={bonus}: best={best[0]} subset={best[1]} "
          f"greedy={greedy[0]} {greedy[1]} all8={all_err} "
          f"best-by-size=" + " ".join(f"{k}:{v[0]}" for k, v in
                                     sorted(by_size.items())))

show("8. Per-config alpha assignments: m=4 configs, alpha in {1/4,1/2,3/4}")
dist = alpha_assignment_census(4, [F(1, 4), F(1, 2), F(3, 4)])
for mean in sorted(dist):
    print(f"mean alpha={mean}: {dist[mean]}/81")

show("9. CE + SupCon gradient alignment census")
rows = grad_census((F(1), F(0)), (F(-1, 2), F(1)),
                   [F(i, 4) for i in range(9)])
for lam, norm2, dot_ce in rows:
    print(f"lam={lam}: |g|^2={norm2} dot(g,g_ce)={dot_ce}")

show("10. Shot allocation census: budget T over C classes")
for total, classes in [(8, 4), (16, 4), (16, 8), (32, 8)]:
    n, p_starved, e_min = allocation_census(total, classes, 0)
    _, p_le1, _ = allocation_census(total, classes, 1)
    print(f"T={total} C={classes}: compositions={n} "
          f"P(some class 0 shots)={p_starved} (~{float(p_starved):.3f}) "
          f"P(min<=1)={p_le1} (~{float(p_le1):.3f}) E[min]={e_min}")

show("11. Abstract arithmetic")
for key, val in abstract_arithmetic().items():
    print(f"{key}={val} (~{float(val):.4f})")
