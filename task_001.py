import math

def phi(x):
    return 3 * x**2 - 2 * math.tan(x)

def golden_section(a=0.0, b=1.0, eps=1e-4, delta=1e-5):
    rho = (math.sqrt(5) - 1) / 2

    x1 = a + (1 - rho) * (b - a)
    x2 = a + rho * (b - a)
    f1 = phi(x1)
    f2 = phi(x2)

    i = 0
    while True:
        i += 1

        if f1 > f2:
            a = x1
            x1 = x2
            f1 = f2
            x2 = a + rho * (b - a)
            f2 = phi(x2)
        else:
            b = x2
            x2 = x1
            f2 = f1
            x1 = a + (1 - rho) * (b - a)
            f1 = phi(x1)

        s = (a + b) / 2
        fs = phi(s)
        length = abs(b - a)
        f_diff = abs(phi(b) - phi(a))

        if length <= eps and f_diff <= delta:
            return i, s, fs, length, f_diff

if __name__ == "__main__":
    i, s, fs, length, f_diff = golden_section()

    print("迭代次数(i):", i)
    print("极小点(s*):", s)
    print("极小值(phi(s*)):", fs)
    print("|bi - ai|:", length)
    print("|phi(bi) - phi(ai)|:", f_diff)