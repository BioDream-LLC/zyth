use std::collections::HashMap;
fn main() {
    let mut counts: HashMap<String, i64> = HashMap::new();
    for i in 0..300000 {
        let w = format!("w{}", i % 1000);
        *counts.entry(w).or_insert(0) += 1;
    }
    println!("{} {}", counts.len(), counts["w7"]);
}
