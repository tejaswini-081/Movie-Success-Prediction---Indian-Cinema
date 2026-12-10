"""Optimise marketing spend across channels using steepest descent.
NOTE: Real channel-wise spend/response data is not public. We ASSUME a diminishing-returns
response curve  R_i(x) = a_i * ln(1 + x / s_i)  per channel and state this as an assumption in the report."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np

channels = ["TV", "Digital/Social", "Outdoor", "Print", "Influencer"]
a = np.array([30, 45, 20, 10, 35.])      # max effectiveness (assumed)
s = np.array([8, 4, 6, 5, 3.])           # saturation scale (assumed)
B = 50.0                                  # total marketing budget (Rs crore)
lam = 5.0                                 # penalty weight for budget constraint

def response(x): return np.sum(a * np.log1p(x / s))
def f(x):        # minimise: -response + penalty for violating sum(x)=B, and x>=0 handled by clipping
    return -response(x) + lam * (x.sum() - B) ** 2
def grad(x):     return -a / (s + x) + 2 * lam * (x.sum() - B)

def steepest_descent(x0, tol=1e-6, max_iter=5000):
    x, hist = x0.copy(), []
    for k in range(max_iter):
        g = grad(x); hist.append(f(x))
        if np.linalg.norm(g) < tol: break
        d = -g
        t = 1.0                                   # backtracking line search (Armijo)
        while f(np.clip(x + t*d, 0, None)) > f(x) - 1e-4 * t * (g @ g) and t > 1e-12:
            t *= 0.5
        x = np.clip(x + t * d, 0, None)
    return x, hist, k + 1

x0 = np.full(len(channels), B / len(channels))
x_opt, hist, iters = steepest_descent(x0)
x_opt *= B / x_opt.sum()                          # final projection onto budget

print(f"Converged in {iters} iterations")
print(f"Equal split response : {response(x0):.2f}")
print(f"Optimised response   : {response(x_opt):.2f}  (+{(response(x_opt)/response(x0)-1)*100:.1f}%)")
for c, e, o in zip(channels, x0, x_opt): print(f"  {c:15s} equal={e:5.1f}  optimised={o:5.1f} cr")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(hist); ax[0].set_title("Steepest descent convergence"); ax[0].set_xlabel("Iteration"); ax[0].set_ylabel("Objective")
w = .38; i = np.arange(len(channels))
ax[1].bar(i - w/2, x0, w, label="Equal split"); ax[1].bar(i + w/2, x_opt, w, label="Optimised")
ax[1].set_xticks(i); ax[1].set_xticklabels(channels, rotation=20); ax[1].set_ylabel("Spend (Rs cr)"); ax[1].legend()
plt.tight_layout(); plt.savefig("outputs/steepest_descent.png", dpi=150)
