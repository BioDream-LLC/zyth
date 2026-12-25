def main():
    lines = []
    for i in range(100000):
        lines.append(f"{i},{i * 3},name{i % 97}")
    total = 0
    longest = ""
    for line in lines:
        parts = line.split(",")
        total += int(parts[1])
        if len(parts[2]) > len(longest):
            longest = parts[2]
    print(total, longest, len("\n".join(lines)))
main()
