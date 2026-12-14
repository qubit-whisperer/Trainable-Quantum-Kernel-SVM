"""Compare exact two-qubit fidelity kernels with a classical RBF kernel."""
import csv
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from sklearn.datasets import make_moons
from sklearn.metrics import hinge_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


def states(X, theta):
    """RY(2au), RY(2bv), then controlled phase p*u*v in little-endian order."""
    a, b, p = theta
    u, v = X.T
    c, d = np.cos([a*u, b*v])
    s, r = np.sin([a*u, b*v])
    return np.column_stack([c*d, s*d, c*r, s*r*np.exp(1j*p*u*v)])


def kernel(A, B):
    return abs(A @ B.conj().T)**2


def train(X, y):
    folds = list(StratifiedKFold(4, shuffle=True, random_state=7).split(X, y))
    target = np.outer(2*y-1, 2*y-1)
    bounds = [(0.1, 3), (0.1, 3), (-4, 4)]
    start = np.ones(3)

    def objective(theta, align):
        A = states(X, theta)
        K = kernel(A, A)
        if align:
            # Labels are balanced, so the target is already centered.
            K = K - K.mean(0) - K.mean(1)[:, None] + K.mean()
            return -np.sum(K*target)/(len(y)*np.linalg.norm(K))
        scores = []
        for i, j in folds:
            model = SVC(kernel="precomputed").fit(K[np.ix_(i, i)], y[i])
            margin = model.decision_function(K[np.ix_(j, i)])
            scores.append(hinge_loss(y[j], margin))
        return np.mean(scores)

    params = {"Fixed": start}
    for name, method in [("Alignment", "L-BFGS-B"), ("Hinge", "Powell")]:
        fit = minimize(objective, start, args=(name == "Alignment",),
                       method=method, bounds=bounds)
        if not fit.success:
            raise RuntimeError(fit.message)
        params[name] = fit.x
    return params


def run():
    X, y = make_moons(300, noise=.2, random_state=17)
    params = train(X, y)
    T, t = make_moons(1000, noise=.2, random_state=99)
    u, v = np.meshgrid(np.linspace(-1.7, 2.7, 125), np.linspace(-1.2, 1.8, 90))
    grid = np.c_[u.ravel(), v.ravel()]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    with open("results.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["model", "correct", "total", "a", "b", "p"])
        for ax, (name, theta) in zip(axes.flat, {**params, "RBF": None}.items()):
            if theta is None:
                model = SVC(kernel="rbf").fit(X, y)
                test, surface = T, grid
            else:
                A = states(X, theta)
                K = kernel(A, A)
                assert np.allclose(K.diagonal(), 1)
                assert np.linalg.eigvalsh(K).min() > -1e-8
                model = SVC(kernel="precomputed").fit(K, y)
                test = kernel(states(T, theta), A)
                surface = kernel(states(grid, theta), A)
            errors = model.predict(test) != t
            correct = len(t) - errors.sum()
            writer.writerow([name, correct, len(t), *(theta if theta is not None else [""]*3)])
            z = model.decision_function(surface).reshape(u.shape)
            ax.contourf(u, v, z, [-100, 0, 100], colors=["#dfedff", "#ffe9d6"])
            ax.contour(u, v, z, [0], colors="#18364c")
            ax.scatter(*T.T, c=np.where(t, "#c45110", "#1755ae"), s=5, alpha=.55)
            ax.scatter(*T[errors].T, s=26, facecolors="none", edgecolors="#142633", lw=.7)
            ax.set_title(f"{name}   {correct/len(t):.1%}", loc="left")
    fig.savefig("boundaries.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
