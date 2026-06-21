import numpy as np

def build_A(n):
    A = np.zeros((n, n))

    for i in range(n):
        A[i, i] = 4.0
        if i > 0:
            A[i, i - 1] = -1.0
        if i < n - 1:
            A[i, i + 1] = -1.0

    return A

def build_b(n):
    b = np.full(n, 2.0)
    b[0] = 3.0
    b[-1] = 3.0
    return b

def f(x, A, b):
    return 0.5 * np.dot(x, A @ x) - np.dot(b, x)

def conjugate_gradient(A, b, eps=1e-8, max_iter=10000):
    n = len(b)
    x = np.zeros(n)

    r = b - A @ x
    p = r.copy()

    k = 0

    while np.linalg.norm(r) > eps and k < max_iter:
        Ap = A @ p
        alpha = np.dot(r, r) / np.dot(p, Ap)

        x_new = x + alpha * p
        r_new = r - alpha * Ap

        beta = np.dot(r_new, r_new) / np.dot(r, r)
        p = r_new + beta * p

        x = x_new
        r = r_new
        k += 1

    return k, x

if __name__ == "__main__":
    n = 10

    A = build_A(n)
    b = build_b(n)

    k, x_star = conjugate_gradient(A, b)
    fx_star = f(x_star, A, b)

    print("维数 n =", n)
    print("迭代次数 =", k)
    print("近似最优点 x* =")
    print(x_star)
    print("目标函数值 f(x*) =", fx_star)

    print("理论最优点 =")
    print(np.ones(n))
    print("理论目标函数值 =", -(n + 2))