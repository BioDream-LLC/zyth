function main() {
    const xs = []; let s = 12345;
    for (let i = 0; i < 300000; i++) { s = (s * 75 + 12345) % 65537; xs.push(s % 1000000); }
    const ys = [...xs].sort((a, b) => a - b);
    const pairs = []; for (let i = 0; i < 50000; i++) pairs.push([xs[i] % 100, xs[i]]);
    pairs.sort((a, b) => a[0] - b[0]);
    console.log(ys[0], ys[ys.length - 1], ys[150000], pairs[0][0], pairs[pairs.length - 1][0]);
}
main();
