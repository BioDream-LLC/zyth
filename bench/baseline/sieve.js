function main() {
    const n = 2000000;
    const is = new Array(n + 1).fill(true);
    is[0] = false; is[1] = false;
    for (let i = 2; i * i <= n; i++) {
        if (is[i]) { for (let j = i * i; j <= n; j += i) is[j] = false; }
    }
    let count = 0;
    for (const b of is) if (b) count++;
    console.log(count);
}
main();
