from dataclasses import dataclass
@dataclass
class P:
    x: float
    y: float
    vx: float
    vy: float
def step(ps, dt):
    return [P(p.x + p.vx * dt, p.y + p.vy * dt, p.vx * 0.99, p.vy - 9.8 * dt) for p in ps]
def main():
    ps = [P(float(i), 0.0, 1.0, float(i % 7)) for i in range(1000)]
    for _ in range(200):
        ps = step(ps, 0.01)
    sx = 0.0
    for p in ps:
        sx += p.x + p.y
    print(f"{sx:.3f}")
main()
