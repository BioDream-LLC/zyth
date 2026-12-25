package main

import (
	"fmt"
	"strconv"
)

func main() {
	counts := map[string]int64{}
	for i := 0; i < 300000; i++ {
		w := "w" + strconv.Itoa(i%1000)
		counts[w] = counts[w] + 1
	}
	fmt.Println(len(counts), counts["w7"])
}
