import math

def phi(x):
    return 3 * x**2 - 2 * math.tan(x)

def parabolic_method(a=0.0, b=1.0, eps=1e-4, delta=1e-5):
    x1 = a
    x3 = b
    x2 = (x1 + x3) / 2

    f1 = phi(x1)
    f1 = phi(x1)
    f2 = phi(x2)
    f3 = phi(x3)

    i = 0

    while True:
        i += 1

        numerator = ((x2 - x1)**2) * (f2 - f3) - ((x2 - x3)**2) * (f2 - f1)
        denominator = (x2 - x1) * (f2 - f3) - (x2 - x3) * (f2 - f1)

        if denominator == 0:
            break

        x = x2 - 0.5 * numerator / denominator
        fx = phi(x)

        if x < x2:
            if fx < f2:
                x3 = x2
                f3 = f2
                x2 = x
                f2 = fx
            else:
                x1 = x
                f1 = fx
        else:
            if fx < f2:
                x1 = x2
                f1 = f2
                x2 = x
                f2 = fx
            else:
                x3 = x
                f3 = fx

        length = abs(x3 - x1)
        f_diff = abs(f3 - f1)

        if length <= eps and f_diff <= delta:
            return i, x2, f2, length, f_diff

    return i, x2, f2, length, f_diff

if __name__ == "__main__":
    i, s, fs, length, f_diff = parabolic_method()

    print("迭代次数:", i)
    print("极小点(s*):", s)
    print("极小值(phi(s*)):", fs)
    print("|bi - ai|:", length)
    print("|phi(bi) - phi(ai)|:", f_diff)