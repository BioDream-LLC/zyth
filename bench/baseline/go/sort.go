package main

import (
	"fmt"
	"sort"
)

type pair struct{ a, b int64 }

func main() {
	xs := []int64{}
	s := int64(12345)
	for i := 0; i < 300000; i++ {
		s = (s*75 + 12345) % 65537
		xs = append(xs, s%1000000)
	}
	ys := append([]int64(nil), xs...)
	sort.Slice(ys, func(i, j int) bool { return ys[i] < ys[j] })
	pairs := []pair{}
	for i := 0; i < 50000; i++ {
		pairs = append(pairs, pair{xs[i] % 100, xs[i]})
	}
	sort.SliceStable(pairs, func(i, j int) bool { return pairs[i].a < pairs[j].a })
	fmt.Println(ys[0], ys[len(ys)-1], ys[150000], pairs[0].a, pairs[len(pairs)-1].a)
}
