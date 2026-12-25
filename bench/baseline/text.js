function main() {
    const lines = [];
    for (let i = 0; i < 100000; i++) lines.push(`${i},${i * 3},name${i % 97}`);
    let total = 0, longest = "";
    for (const line of lines) {
        const parts = line.split(",");
        total += parseInt(parts[1]);
        if (parts[2].length > longest.length) longest = parts[2];
    }
    console.log(total, longest, lines.join("\n").length);
}
main();
