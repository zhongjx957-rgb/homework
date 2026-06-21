import numpy as np

def f(x):
    x1, x2 = x
    return x1**2 + 2 * x2**2 - 2 * x1 * x2 - 2 * x1

def grad_f(x):
    x1, x2 = x
    g1 = 2 * x1 - 2 * x2 - 2
    g2 = 4 * x2 - 2 * x1
    return np.array([g1, g2], dtype=float)

def exact_line_search(x, d):
    g = grad_f(x)
    A = np.array([[2.0, -2.0], [-2.0, 4.0]])
    return -np.dot(g, d) / np.dot(d, A @ d)

def fr_conjugate_gradient(x0, eps=1e-8, max_iter=10000):
    x = np.array(x0, dtype=float)
    g = grad_f(x)
    d = -g
    k = 0

    while np.linalg.norm(g) > eps and k < max_iter:
        alpha = exact_line_search(x, d)

        x_new = x + alpha * d
        g_new = grad_f(x_new)

        beta = np.dot(g_new, g_new) / np.dot(g, g)

        d = -g_new + beta * d
        x = x_new
        g = g_new
        k += 1

    return k, x, f(x)

if __name__ == "__main__":
    x0_list = [
        [0.0, 0.0],
        [1.0, 1.0],
        [5.0, 5.0],
        [10.0, 10.0],
        [-8.0, -8.0]
    ]

    print("初始点\t\t迭代次数\t近似最优点\t\t目标函数值")

    for x0 in x0_list:
        k, x, fx = fr_conjugate_gradient(x0)

        print(
            str(x0) + "\t" +
            str(k) + "\t\t" +
            "[" + format(x[0], ".8f") + ", " + format(x[1], ".8f") + "]\t" +
            format(fx, ".12e")
        )