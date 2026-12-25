def main():
    n = 2000000
    is_ = [True] * (n + 1)
    is_[0] = False
    is_[1] = False
    i = 2
    while i * i <= n:
        if is_[i]:
            j = i * i
            while j <= n:
                is_[j] = False
                j += i
        i += 1
    count = 0
    for b in is_:
        if b:
            count += 1
    print(count)
main()
