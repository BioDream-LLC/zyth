fn main() {
    let mut lines: Vec<String> = Vec::new();
    for i in 0..100000i64 {
        lines.push(format!("{},{},name{}", i, i * 3, i % 97));
    }
    let mut total = 0i64;
    let mut longest = String::new();
    for line in &lines {
        let parts: Vec<&str> = line.split(',').collect();
        total += parts[1].parse::<i64>().unwrap_or(0);
        if parts[2].len() > longest.len() {
            longest = parts[2].to_string();
        }
    }
    println!("{} {} {}", total, longest, lines.join("\n").len());
}
