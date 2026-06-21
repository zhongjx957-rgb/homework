import numpy as np

def f(x):
    x1, x2 = x
    return 100 * (x2 - x1**2)**2 + (1 - x1)**2

def grad_f(x):
    x1, x2 = x
    g1 = -400 * x1 * (x2 - x1**2) - 2 * (1 - x1)
    g2 = 200 * (x2 - x1**2)
    return np.array([g1, g2], dtype=float)

def hessian_f(x):
    x1, x2 = x
    h11 = 1200 * x1**2 - 400 * x2 + 2
    h12 = -400 * x1
    h21 = -400 * x1
    h22 = 200
    return np.array([[h11, h12], [h21, h22]], dtype=float)

def modified_hessian(h):
    beta = 1e-4
    tau = 0.0

    while True:
        try:
            h_mod = h + tau * np.eye(2)
            np.linalg.cholesky(h_mod)
            return h_mod
        except np.linalg.LinAlgError:
            if tau == 0.0:
                tau = beta
            else:
                tau *= 2.0

def modified_newton_method(x0, eps=1e-6, max_iter=10000):
    x = np.array(x0, dtype=float)
    k = 0

    while np.linalg.norm(grad_f(x)) > eps and k < max_iter:
        g = grad_f(x)
        h = hessian_f(x)
        h_mod = modified_hessian(h)

        d = np.linalg.solve(h_mod, -g)

        alpha = 1.0
        rho = 0.5
        c = 1e-4
        fx = f(x)

        while f(x + alpha * d) > fx + c * alpha * np.dot(g, d):
            alpha *= rho

        x = x + alpha * d
        k += 1

    return k, x, f(x)

if __name__ == "__main__":
    x0_list = [
        [0.0, 0.0],
        [2.0, 1.0],
        [-1.2, 1.0],
        [2.0, -2.0],
        [20.0, 20.0]
    ]

    print("初始点\t\t迭代次数\t近似最优点\t\t\t目标函数值")

    for x0 in x0_list:
        k, x, fx = modified_newton_method(x0)

        print(
            str(x0) + "\t" +
            str(k) + "\t\t" +
            "[" + format(x[0], ".8f") + ", " + format(x[1], ".8f") + "]\t" +
            format(fx, ".12e")
        )