package main

import (
	"fmt"
	"strconv"
	"strings"
)

func main() {
	lines := []string{}
	for i := 0; i < 100000; i++ {
		lines = append(lines, fmt.Sprintf("%d,%d,name%d", i, i*3, i%97))
	}
	total := int64(0)
	longest := ""
	for _, line := range lines {
		parts := strings.Split(line, ",")
		if v, err := strconv.ParseInt(parts[1], 10, 64); err == nil {
			total += v
		}
		if len(parts[2]) > len(longest) {
			longest = parts[2]
		}
	}
	fmt.Println(total, longest, len(strings.Join(lines, "\n")))
}
