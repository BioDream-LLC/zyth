counts = {}
for i in range(300000):
    w = f"w{i % 1000}"
    counts[w] = counts.get(w, 0) + 1
print(len(counts), counts["w7"])
