def main():
    xs = []
    s = 12345
    for i in range(300000):
        s = (s * 75 + 12345) % 65537
        xs.append(s % 1000000)
    ys = sorted(xs)
    pairs = [(xs[i] % 100, xs[i]) for i in range(50000)]
    pairs.sort(key=lambda p: p[0])
    print(ys[0], ys[-1], ys[150000], pairs[0][0], pairs[-1][0])
main()
