const c = new Map(); for (let i = 0; i < 300000; i++) { const w = `w${i % 1000}`; c.set(w, (c.get(w) ?? 0) + 1); } console.log(c.size, c.get("w7"));
