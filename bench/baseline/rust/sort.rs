fn main() {
    let mut xs: Vec<i64> = Vec::new();
    let mut s = 12345i64;
    for _ in 0..300000 {
        s = (s * 75 + 12345) % 65537;
        xs.push(s % 1000000);
    }
    let mut ys = xs.clone();
    ys.sort();
    let mut pairs: Vec<(i64, i64)> = (0..50000).map(|i| (xs[i] % 100, xs[i])).collect();
    pairs.sort_by_key(|p| p.0);
    println!("{} {} {} {} {}", ys[0], ys[ys.len() - 1], ys[150000], pairs[0].0, pairs[pairs.len() - 1].0);
}
