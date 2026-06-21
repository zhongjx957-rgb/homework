import numpy as np

def f(x):
    x1, x2 = x
    return 100 * (x2 - x1**2)**2 + (1 - x1)**2

def grad_f(x):
    x1, x2 = x
    g1 = -400 * x1 * (x2 - x1**2) - 2 * (1 - x1)
    g2 = 200 * (x2 - x1**2)
    return np.array([g1, g2], dtype=float)

def gradient_method(x0, eps=1e-6, max_iter=200000):
    x = np.array(x0, dtype=float)
    k = 0

    while np.linalg.norm(grad_f(x)) > eps and k < max_iter:
        g = grad_f(x)
        d = -g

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
        k, x, fx = gradient_method(x0)

        print(
            str(x0) + "\t" +
            str(k) + "\t\t" +
            "[" + format(x[0], ".8f") + ", " + format(x[1], ".8f") + "]\t" +
            format(fx, ".12e")
        )