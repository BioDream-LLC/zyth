#!/usr/bin/env python3
"""Writes src/adaptation.zyth: the field table of message 18 (RDA adaptation data, STATUS
item 200) from MetPy 1.7.1's metpy/io/_nexrad_msgs/msg18.py (BSD-3-Clause, MetPy
Developers), the names, layouts and descriptions as MetPy has them.

    python3 make_adaptation_table.py        (needs metpy)
"""
import os

from metpy.io._nexrad_msgs.msg18 import descriptions, fields

HERE = os.path.dirname(os.path.abspath(__file__))
lines = []
for name, fmt in fields:
    lines.append(f"{name or '-'} {fmt}")
desc = [f"{k}\t{v}" for k, v in descriptions.items()]
def zstr(s):
    assert '"""' not in s and "\\" not in s
    return s
out = f'''//! The field table of message 18, RDA adaptation data (STATUS item 200): every field's name and
//! layout in order (big-endian: `f` a 32-bit float, `L` an unsigned and `l` a signed 32-bit
//! integer, `Ns` N bytes of text or of a VCP, `Nx` N spare bytes; `-` for spares) and each
//! field's description. From MetPy 1.7.1's metpy/io/_nexrad_msgs/msg18.py (BSD-3-Clause,
//! Copyright (c) 2014,2015 MetPy Developers), written by tests/make_adaptation_table.py.

/// "NAME layout" a line, in order ({len(fields)} fields, {sum(1 for n, f in fields if n)} named)
pub const FIELDS: str = r"""
{zstr(chr(10).join(lines))}
"""

/// "NAME<tab>description" a line
pub const DESCRIPTIONS: str = r"""
{zstr(chr(10).join(desc))}
"""

/// The description of field `name` (MetPy's), if it is one.
pub fn describe(name: str) -> ?str {{
    for l in DESCRIPTIONS.split("\\n") {{
        let p = l.split("\\t")
        if p.len() == 2 && p[0] == name {{ return Some(p[1]) }}
    }}
    return None
}}
'''
open(os.path.join(HERE, "..", "src", "adaptation.zyth"), "w").write(out)
