function step(ps, dt) { return ps.map(p => ({ x: p.x + p.vx * dt, y: p.y + p.vy * dt, vx: p.vx * 0.99, vy: p.vy - 9.8 * dt })); }
function main() {
    let ps = [];
    for (let i = 0; i < 1000; i++) ps.push({ x: i, y: 0, vx: 1, vy: i % 7 });
    for (let k = 0; k < 200; k++) ps = step(ps, 0.01);
    let sx = 0;
    for (const p of ps) sx += p.x + p.y;
    console.log(sx.toFixed(3));
}
main();
