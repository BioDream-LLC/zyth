#[derive(Clone, Copy)]
struct P { x: f64, y: f64, vx: f64, vy: f64 }
fn step(ps: &[P], dt: f64) -> Vec<P> {
    ps.iter().map(|p| P { x: p.x + p.vx * dt, y: p.y + p.vy * dt, vx: p.vx * 0.99, vy: p.vy - 9.8 * dt }).collect()
}
fn main() {
    let mut ps: Vec<P> = Vec::new();
    for i in 0..1000 {
        ps.push(P { x: i as f64, y: 0.0, vx: 1.0, vy: (i % 7) as f64 });
    }
    for _ in 0..200 {
        ps = step(&ps, 0.01);
    }
    let sx: f64 = ps.iter().map(|p| p.x + p.y).sum();
    println!("{:.3}", sx);
}
