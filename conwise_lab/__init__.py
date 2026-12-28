"""conwise-lab: exact census of projector blending + grid-ensemble mechanics.

Inspired only by the abstract of arXiv:2612.39196 (ConWise-FT).  The lab
formalises its own toy model from scratch; it does not reproduce the paper's
model, training, or measurements.  All census arithmetic is exact
``Fraction`` unless a function says otherwise.
"""

from fractions import Fraction
from itertools import product
from math import comb

F = Fraction


# --------------------------------------------------------------------------
# 1. Blending a fine-tuned projector back toward the pre-trained one.
#    Toy error model:  E(alpha) = (1-alpha)^2 * B + alpha^2 * V
#    B = squared bias of the frozen (zero-shot) projector on the target task,
#    V = variance of the few-shot fine-tuned projector around its mean.
#    alpha = 0 keeps pre-trained weights, alpha = 1 keeps fine-tuned weights.
# --------------------------------------------------------------------------

def blend_error(bias2, var, alpha):
    return (1 - alpha) ** 2 * bias2 + alpha ** 2 * var


def optimal_alpha(bias2, var):
    """alpha* = B / (B + V); error there is B*V/(B+V)."""
    if bias2 + var == 0:
        return F(0)
    return bias2 / (bias2 + var)


def alpha_grid_regret(bias2, var, step=F(1, 8)):
    """Best error on the alpha grid {0, step, ..., 1} minus the optimum."""
    n = int(1 / step)
    best = min(blend_error(bias2, var, F(i, n)) for i in range(n + 1))
    opt = blend_error(bias2, var, optimal_alpha(bias2, var))
    return best - opt


# --------------------------------------------------------------------------
# 2. Averaging an ensemble of k projectors with pairwise error correlation
#    rho:  Var(mean) = sigma^2 * (rho + (1-rho)/k).  Averaging cannot beat
#    the correlated floor rho*sigma^2.
# --------------------------------------------------------------------------

def ensemble_var(sigma2, rho, k):
    return sigma2 * (rho + (1 - rho) / k)


def effective_k(rho, k):
    """Variance-reduction factor sigma^2 / Var(mean)."""
    return 1 / (rho + (1 - rho) / k)


# --------------------------------------------------------------------------
# 3. Few-shot scaling: fine-tune variance V(s) = V1 / s for s shots/class,
#    so the optimal blend weight moves toward the fine-tuned projector as
#    shots grow.  Combined with ensemble averaging over k configs.
# --------------------------------------------------------------------------

def alpha_star_shots(bias2, var1, shots, rho=F(0), k=1):
    var = ensemble_var(var1 / shots, rho, k)
    return optimal_alpha(bias2, var)


# --------------------------------------------------------------------------
# 4. Hyperparameter grid census: axes of sizes a1 x a2 x ... ; training the
#    whole grid in one batched run on cached features costs one projector
#    fit per config, but feature extraction is paid once.
# --------------------------------------------------------------------------

def grid_size(axes):
    n = 1
    for a in axes:
        n *= a
    return n


def cached_cost(n_configs, extract, fit):
    """Total cost with cached features vs re-extracting per config."""
    cached = extract + n_configs * fit
    naive = n_configs * (extract + fit)
    return cached, naive


# --------------------------------------------------------------------------
# 5. Winner's curse: pick the config with the best validation accuracy
#    (n val trials each, exact binomial census) vs averaging all configs.
#    True accuracies are fixed; validation outcomes are independent
#    Binomial(n, a_i).  Ties broken toward the lower index.
# --------------------------------------------------------------------------

def _binom_pmf(n, p, j):
    return F(comb(n, j)) * p ** j * (1 - p) ** (n - j)


def selection_census(true_accs, n_val):
    """Exact E[true acc of argmax-val config] and E[max val acc]."""
    m = len(true_accs)
    pmfs = [[_binom_pmf(n_val, a, j) for j in range(n_val + 1)]
            for a in true_accs]
    e_true = F(0)
    e_val = F(0)
    for outcome in product(range(n_val + 1), repeat=m):
        prob = F(1)
        for i, j in enumerate(outcome):
            prob *= pmfs[i][j]
        if prob == 0:
            continue
        best = max(range(m), key=lambda i: (outcome[i], -i))
        e_true += prob * true_accs[best]
        e_val += prob * F(outcome[best], n_val)
    return e_true, e_val


# --------------------------------------------------------------------------
# 6. Choosing the blend weight alpha on a noisy validation set: true error
#    is quadratic in alpha; each grid point's val estimate is perturbed by
#    noise in {-e, 0, +e} with probabilities (1/4, 1/2, 1/4), independent.
#    Exact census over all 3^g noise outcomes.
# --------------------------------------------------------------------------

def alpha_selection_census(bias2, var, alphas, noise):
    weights = [(F(1, 4), -noise), (F(1, 2), F(0)), (F(1, 4), noise)]
    true_err = [blend_error(bias2, var, a) for a in alphas]
    e_err = F(0)
    p_optimal = F(0)
    best_true = min(true_err)
    for outcome in product(range(3), repeat=len(alphas)):
        prob = F(1)
        est = []
        for i, o in enumerate(outcome):
            prob *= weights[o][0]
            est.append(true_err[i] + weights[o][1])
        pick = min(range(len(alphas)), key=lambda i: (est[i], i))
        e_err += prob * true_err[pick]
        if true_err[pick] == best_true:
            p_optimal += prob
    return e_err, p_optimal


# --------------------------------------------------------------------------
# 7. Subset ensemble census (bitmask): m configs with individual errors
#    e_i; a subset S has error mean(e_i) - bonus*(1 - 1/|S|) where bonus
#    models decorrelation gain.  Census all non-empty subsets; compare the
#    optimal subset with greedy forward selection and with using all m.
# --------------------------------------------------------------------------

def subset_error(errors, subset, bonus):
    k = len(subset)
    return sum(errors[i] for i in subset) / k - bonus * (1 - F(1, k))


def subset_census(errors, bonus):
    m = len(errors)
    best = None
    best_by_size = {}
    for mask in range(1, 1 << m):
        subset = [i for i in range(m) if mask >> i & 1]
        err = subset_error(errors, subset, bonus)
        k = len(subset)
        if k not in best_by_size or err < best_by_size[k][0]:
            best_by_size[k] = (err, tuple(subset))
        if best is None or err < best[0]:
            best = (err, tuple(subset))
    # greedy forward selection
    greedy = []
    remaining = set(range(m))
    cur = None
    while remaining:
        cand = min(remaining,
                   key=lambda i: subset_error(errors, greedy + [i], bonus))
        err = subset_error(errors, greedy + [cand], bonus)
        if cur is not None and err >= cur:
            break
        greedy.append(cand)
        remaining.discard(cand)
        cur = err
    all_err = subset_error(errors, list(range(m)), bonus)
    return best, best_by_size, (cur, tuple(greedy)), all_err


# --------------------------------------------------------------------------
# 8. Per-config blend weights then averaging == one effective blend:
#    mean_i[(1-a_i) W0 + a_i W_i] = (1-mean a) W0 + mean_i[a_i W_i].
#    If the W_i share mean Wbar, the deviation from blending the plain
#    average with alpha=mean a is Cov(a_i, W_i)-shaped; census over alpha
#    assignments from a small set.
# --------------------------------------------------------------------------

def effective_alpha(alphas):
    return sum(alphas) / len(alphas)


def alpha_assignment_census(m, choices):
    """Distribution of mean alpha over all choices^m assignments."""
    dist = {}
    for assignment in product(choices, repeat=m):
        mean = effective_alpha(list(assignment))
        dist[mean] = dist.get(mean, 0) + 1
    return dist


# --------------------------------------------------------------------------
# 9. CE + supervised-contrastive gradient alignment (toy vectors in Q^2):
#    total gradient g = g_ce + lam * g_supcon; census over lam grid of the
#    exact squared norm and dot with g_ce (descent on CE needs dot > 0).
# --------------------------------------------------------------------------

def grad_census(g_ce, g_sup, lams):
    rows = []
    for lam in lams:
        g = (g_ce[0] + lam * g_sup[0], g_ce[1] + lam * g_sup[1])
        norm2 = g[0] ** 2 + g[1] ** 2
        dot_ce = g[0] * g_ce[0] + g[1] * g_ce[1]
        rows.append((lam, norm2, dot_ce))
    return rows


# --------------------------------------------------------------------------
# 10. Shot allocation census: distribute a budget of T labelled examples
#     over C classes (compositions); how often is some class starved
#     (<= t shots) under uniform random allocation?
# --------------------------------------------------------------------------

def allocation_census(total, classes, starved_at_most):
    """Exact fraction of compositions where min class count <= threshold,
    and the expected min count, via stars-and-bars counts:
    #{min >= t} = C(total - classes*t + classes - 1, classes - 1)."""
    n = comb(total + classes - 1, classes - 1)

    def count_min_at_least(t):
        rest = total - classes * t
        if rest < 0:
            return 0
        return comb(rest + classes - 1, classes - 1)

    p_starved = 1 - F(count_min_at_least(starved_at_most + 1), n)
    e_min = sum(F(count_min_at_least(t), n)
                for t in range(1, total // classes + 1))
    return n, p_starved, e_min


# --------------------------------------------------------------------------
# 11. Abstract arithmetic (exact): reported averages and inference parity.
# --------------------------------------------------------------------------

def abstract_arithmetic():
    conwise = F(6770, 100)      # 67.70% average, 1..16 shots
    biomedcoop = F(6417, 100)   # 64.17%
    return {
        "gap_pp": conwise - biomedcoop,
        "relative_gain": (conwise - biomedcoop) / biomedcoop,
        "error_ratio": (100 - conwise) / (100 - biomedcoop),
    }
