import sympy as sp

x1, x2, alpha = sp.symbols("x1 x2 alpha")

def f(x1, x2):
    return 10 * x1**2 - x1 * x2 + x2**2

xk = sp.Matrix([-2, 1])
dk = sp.Matrix([1, -2])

x_new = xk + alpha * dk

phi = f(x_new[0], x_new[1])

dphi = sp.diff(phi, alpha)

alpha_star = sp.solve(dphi, alpha)[0]

x_next = x_new.subs(alpha, alpha_star)

f_xk = f(xk[0], xk[1])
f_xnext = sp.simplify(f(x_next[0], x_next[1]))

print("最优步长因子 =", alpha_star)
print("下一迭代点 =", x_next)
print("当前点函数值 =", f_xk)
print("下一点函数值 =", f_xnext)