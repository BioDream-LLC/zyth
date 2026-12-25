package main

import "fmt"

func main() {
	n := 2000000
	is := make([]bool, n+1)
	for k := range is {
		is[k] = true
	}
	is[0], is[1] = false, false
	for i := 2; i*i <= n; i++ {
		if is[i] {
			for j := i * i; j <= n; j += i {
				is[j] = false
			}
		}
	}
	count := 0
	for _, b := range is {
		if b {
			count++
		}
	}
	fmt.Println(count)
}
