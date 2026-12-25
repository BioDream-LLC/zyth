package main

import "fmt"

type P struct{ x, y, vx, vy float64 }

func step(ps []P, dt float64) []P {
	out := make([]P, len(ps))
	for i, p := range ps {
		out[i] = P{p.x + p.vx*dt, p.y + p.vy*dt, p.vx * 0.99, p.vy - 9.8*dt}
	}
	return out
}

func main() {
	ps := []P{}
	for i := 0; i < 1000; i++ {
		ps = append(ps, P{float64(i), 0, 1, float64(i % 7)})
	}
	for k := 0; k < 200; k++ {
		ps = step(ps, 0.01)
	}
	sx := 0.0
	for _, p := range ps {
		sx += p.x + p.y
	}
	fmt.Printf("%.3f\n", sx)
}
