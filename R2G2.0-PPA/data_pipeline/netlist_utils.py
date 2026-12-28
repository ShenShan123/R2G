#!/usr/bin/env python3
"""Standalone pure-English EDA netlist, Liberty, LEF, and DEF parsing utilities for R2G2.0-PPA."""
from __future__ import annotations

import collections
import gzip
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator


def canonical_name(name: str) -> str:
    """Normalize Verilog/DEF escaped identifiers to a canonical form."""
    s = name.strip()
    if s.startswith("\\"):
        s = s[1:]
    s = s.replace("\\/", "/").replace("\\[", "[").replace("\\]", "]").replace("\\.", ".")
    return s.strip()


def read_text_maybe_gz(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            return f.read()
    return path.read_text(encoding="utf-8", errors="ignore")


def parse_liberty_cells(lib_paths: list[Path]) -> dict[str, dict[str, Any]]:
    """Lightweight pure-Python Liberty (.lib) parser extracting cell area, leakage, and pin priors.

    Returns dict keyed by UPPERCASE cell master name:
      {
        "area": float,
        "cell_leakage_power": float,
        "pins": {
          "<pin_name>": {
            "direction": "INPUT" | "OUTPUT" | "INOUT",
            "capacitance_ff": float,
            "max_capacitance_ff": float,
            "clock": bool,
            "function": str,
          }
        }
      }
    """
    cells: dict[str, dict[str, Any]] = {}
    cap_unit_to_ff = 1.0

    cell_re = re.compile(r'^\s*cell\s*\(\s*"?([^"\s\)]+)"?\s*\)\s*\{')
    pin_re = re.compile(r'^\s*pin\s*\(\s*"?([^"\s\)]+)"?\s*\)\s*\{')
    cap_unit_re = re.compile(r'capacitive_load_unit\s*\(\s*([0-9.eE+-]+)\s*,\s*"?([a-zA-Z]+)"?\s*\)')

    for lp in lib_paths:
        if not lp.is_file():
            continue
        text = lp.read_text(encoding="utf-8", errors="ignore")
        m_u = cap_unit_re.search(text[:8000])
        if m_u:
            scale = float(m_u.group(1))
            unit = m_u.group(2).lower()
            unit_mul = {"ff": 1.0, "pf": 1e3, "nf": 1e6, "uf": 1e9, "f": 1e15}.get(unit, 1.0)
            cap_unit_to_ff = scale * unit_mul

        depth = 0
        cur_cell: str | None = None
        cell_depth = -1
        cur_pin: str | None = None
        pin_depth = -1

        for raw in text.splitlines():
            s = raw.strip()
            if not s or s.startswith("/*") or s.startswith("//") or s.startswith("*"):
                continue

            if cur_cell is None:
                mc = cell_re.match(s)
                if mc:
                    cur_cell = mc.group(1).upper()
                    cells.setdefault(cur_cell, {"area": 0.0, "cell_leakage_power": 0.0, "pins": {}})
                    cell_depth = depth
            else:
                if cur_pin is None and depth == cell_depth + 1:
                    mp = pin_re.match(s)
                    if mp:
                        cur_pin = mp.group(1)
                        cells[cur_cell]["pins"].setdefault(
                            cur_pin,
                            {
                                "direction": "INPUT",
                                "capacitance_ff": 0.0,
                                "max_capacitance_ff": 0.0,
                                "clock": False,
                                "function": "",
                            },
                        )
                        pin_depth = depth
                    elif s.startswith("area"):
                        m = re.search(r"area\s*:\s*([0-9.eE+-]+)", s)
                        if m:
                            cells[cur_cell]["area"] = float(m.group(1))
                    elif s.startswith("cell_leakage_power"):
                        m = re.search(r"cell_leakage_power\s*:\s*([0-9.eE+-]+)", s)
                        if m:
                            cells[cur_cell]["cell_leakage_power"] = float(m.group(1))
                elif cur_pin is not None and depth == pin_depth + 1:
                    pdict = cells[cur_cell]["pins"][cur_pin]
                    if s.startswith("direction"):
                        m = re.search(r'direction\s*:\s*"?([a-zA-Z]+)"?', s)
                        if m:
                            pdict["direction"] = m.group(1).upper()
                    elif s.startswith("capacitance"):
                        m = re.search(r"capacitance\s*:\s*([0-9.eE+-]+)", s)
                        if m:
                            pdict["capacitance_ff"] = float(m.group(1)) * cap_unit_to_ff
                    elif s.startswith("max_capacitance"):
                        m = re.search(r"max_capacitance\s*:\s*([0-9.eE+-]+)", s)
                        if m:
                            pdict["max_capacitance_ff"] = float(m.group(1)) * cap_unit_to_ff
                    elif s.startswith("clock"):
                        if "true" in s.lower():
                            pdict["clock"] = True
                    elif s.startswith("function"):
                        m = re.search(r'function\s*:\s*"([^"]+)"', s)
                        if m:
                            pdict["function"] = m.group(1).strip()

            depth += s.count("{") - s.count("}")
            if cur_pin is not None and depth <= pin_depth:
                cur_pin = None
                pin_depth = -1
            if cur_cell is not None and depth <= cell_depth:
                cur_cell = None
                cell_depth = -1

    return cells


class LibertyLibrary:
    """Identifies Liberty-verified non-inverting unary buffers for canonical signal-group alignment."""

    def __init__(self, cells: dict[str, dict[str, Any]]) -> None:
        self.cells = cells
        self._unary_cache: dict[str, tuple[str, str, int] | None] = {}

    def unary(self, master: str) -> tuple[str, str, int] | None:
        mu = master.upper()
        if mu in self._unary_cache:
            return self._unary_cache[mu]
        cinfo = self.cells.get(mu)
        if not cinfo:
            self._unary_cache[mu] = None
            return None
        pins = cinfo.get("pins", {})
        ins = [pn for pn, pd in pins.items() if pd.get("direction") == "INPUT"]
        outs = [pn for pn, pd in pins.items() if pd.get("direction") == "OUTPUT"]
        if len(ins) != 1 or len(outs) != 1:
            self._unary_cache[mu] = None
            return None
        ip, op = ins[0], outs[0]
        fn = pins[op].get("function", "").replace(" ", "").strip("()")
        if fn == ip:
            res: tuple[str, str, int] | None = (ip, op, 0)  # non-inverting buffer
        elif fn in (f"!{ip}", f"'{ip}", f"{ip}'", f"(!{ip})"):
            res = (ip, op, 1)  # inverter
        else:
            res = None
        self._unary_cache[mu] = res
        return res


def buffer_groups(base: SimpleNamespace, library: LibertyLibrary) -> tuple[SimpleNamespace, dict[str, str], list[dict[str, Any]]]:
    """Build input-only fixed non-inverting buffer signal groups (for stable net_routed_wl alignment).

    Merges only Liberty-verified non-inverting buffers (phase == 0); never merges inverters,
    combinational logic, sequential cells, or opaque macros.
    """
    masters = dict(zip(base.gate_names, base.gate_masters))
    pins: dict[str, dict[str, str]] = collections.defaultdict(dict)
    for n, i, p in zip(base.connection_net_names, base.connection_inst_names, base.connection_pin_names):
        pins[i][p] = n

    parent = {n: n for n in base.net_names}

    def root(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    removed: list[dict[str, Any]] = []
    for inst, master in masters.items():
        unary = library.unary(master)
        if unary and unary[2] == 0 and unary[0] in pins[inst] and unary[1] in pins[inst]:
            a, b = pins[inst][unary[0]], pins[inst][unary[1]]
            ra, rb = root(a), root(b)
            if ra != rb:
                parent[rb] = ra
            removed.append({
                "instance": inst,
                "master": master,
                "input_net": a,
                "output_net": b,
                "input_pin": unary[0],
                "output_pin": unary[1],
                "phase": 0,
            })

    groups: dict[str, list[str]] = collections.defaultdict(list)
    for n in base.net_names:
        groups[root(n)].append(n)

    membership = {n: min(members) for members in groups.values() for n in members}
    excluded = {r["instance"] for r in removed}
    triples = [
        (membership[n], i, p)
        for n, i, p in zip(base.connection_net_names, base.connection_inst_names, base.connection_pin_names)
        if i not in excluded
    ]
    gates = [i for i in base.gate_names if i not in excluded]
    grouped = SimpleNamespace(
        gate_names=gates,
        gate_masters=[masters[i] for i in gates],
        net_names=sorted(set(membership.values())),
        connection_net_names=[r[0] for r in triples],
        connection_inst_names=[r[1] for r in triples],
        connection_pin_names=[r[2] for r in triples],
        io_pin_names=base.io_pin_names,
        io_pin_net_names=[membership[n] for n in base.io_pin_net_names],
        io_pin_directions=base.io_pin_directions,
    )
    return grouped, membership, removed


def build_base_and_wl_groups_from_yosys_json(
    yosys_json_path: Path,
    top_module: str,
    lib_paths: list[Path],
) -> tuple[SimpleNamespace, SimpleNamespace, dict[str, str], LibertyLibrary, dict[str, dict[str, Any]]]:
    """Construct canonical gate/pin/net entities and fixed signal groups from Yosys JSON."""
    lib_cells = parse_liberty_cells(lib_paths)
    library = LibertyLibrary(lib_cells)
    raw = json.loads(read_text_maybe_gz(yosys_json_path))
    mod = raw["modules"][top_module]

    bit_to_net: dict[int, str] = {}
    io_pins: list[tuple[str, str, str]] = []

    for pname, pinfo in sorted(mod.get("ports", {}).items()):
        direction = pinfo["direction"].upper()
        bits = pinfo["bits"]
        for bi, bit in enumerate(bits):
            io_name = pname if len(bits) == 1 else f"{pname}[{bi}]"
            if isinstance(bit, int):
                bit_to_net.setdefault(bit, io_name)
                io_pins.append((io_name, bit_to_net[bit], direction))

    for nname, ninfo in sorted(mod.get("netnames", {}).items()):
        if ninfo.get("hide_name", 0):
            continue
        bits = ninfo["bits"]
        for bi, bit in enumerate(bits):
            if isinstance(bit, int) and bit not in bit_to_net:
                bit_to_net[bit] = nname if len(bits) == 1 else f"{nname}[{bi}]"

    cells_dict = mod.get("cells", {})
    for cinfo in cells_dict.values():
        for pcon in cinfo.get("connections", {}).values():
            for bit in pcon:
                if isinstance(bit, int) and bit not in bit_to_net:
                    bit_to_net[bit] = f"_bit_{bit}_"

    gates: dict[str, str] = {}
    triples: list[tuple[str, str, str]] = []
    all_nets: set[str] = {n for _, n, _ in io_pins}

    for cname, cinfo in sorted(cells_dict.items()):
        master = cinfo["type"]
        gates[cname] = master
        for pin_name, bits in sorted(cinfo.get("connections", {}).items()):
            for bi, bit in enumerate(bits):
                if isinstance(bit, int):
                    nname = bit_to_net[bit]
                    pname = pin_name if len(bits) == 1 else f"{pin_name}[{bi}]"
                    triples.append((nname, cname, pname))
                    all_nets.add(nname)

    gate_names = sorted(gates.keys())
    base = SimpleNamespace(
        gate_names=gate_names,
        gate_masters=[gates[g] for g in gate_names],
        net_names=sorted(all_nets),
        connection_net_names=[t[0] for t in triples],
        connection_inst_names=[t[1] for t in triples],
        connection_pin_names=[t[2] for t in triples],
        io_pin_names=[x[0] for x in io_pins],
        io_pin_net_names=[x[1] for x in io_pins],
        io_pin_directions=[x[2] for x in io_pins],
    )
    grouped, membership, _ = buffer_groups(base, library)
    return base, grouped, membership, library, lib_cells


def parse_lef_macro_sizes(lef_paths: list[Path]) -> dict[str, tuple[float, float, int]]:
    """Parse one or more Macro LEF files into {MASTER_UPPER: (width_um, height_um, pin_count)}."""
    out: dict[str, tuple[float, float, int]] = {}
    for lp in lef_paths:
        if not lp.is_file():
            continue
        cur_macro: str | None = None
        w = h = 0.0
        pins = 0
        for raw in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.strip()
            if s.startswith("MACRO "):
                cur_macro = s.split()[1].upper()
                w = h = 0.0
                pins = 0
            elif cur_macro is not None:
                if s.startswith("SIZE ") and " BY " in s:
                    toks = s.split()
                    w = float(toks[1])
                    h = float(toks[3])
                elif s.startswith("PIN "):
                    pins += 1
                elif s == f"END {cur_macro}" or s.startswith(f"END {cur_macro} "):
                    out[cur_macro] = (w, h, pins)
                    cur_macro = None
    return out


def parse_tech_lef(tech_lef_paths: list[Path]) -> dict[str, dict[str, float]]:
    """Parse routing metal layer pitches (um) from Tech LEF."""
    layers: dict[str, dict[str, float]] = {}
    for lp in tech_lef_paths:
        if not lp.is_file():
            continue
        cur_layer: str | None = None
        is_routing = False
        pitch = 0.0
        for raw in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.strip()
            if s.startswith("LAYER "):
                cur_layer = s.split()[1]
                is_routing = False
                pitch = 0.0
            elif cur_layer is not None:
                if s.startswith("TYPE ") and "ROUTING" in s.upper():
                    is_routing = True
                elif s.startswith("PITCH "):
                    toks = s.replace(";", "").split()
                    if len(toks) >= 2:
                        pitch = float(toks[1])
                elif s == f"END {cur_layer}":
                    if is_routing and pitch > 0:
                        layers[cur_layer] = {"pitch_um": pitch}
                    cur_layer = None
    return layers


def parse_def_header(def_path: Path) -> dict[str, Any]:
    """Parse UNITS DISTANCE MICRONS and DIEAREA from a DEF file."""
    dbu = 2000.0
    die = (0, 0, 0, 0)
    with def_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s.startswith("UNITS DISTANCE MICRONS"):
                m = re.search(r"MICRONS\s+(\d+)", s)
                if m:
                    dbu = float(m.group(1))
            elif s.startswith("DIEAREA"):
                nums = [int(x) for x in re.findall(r"-?\d+", s)]
                if len(nums) >= 4:
                    die = (nums[0], nums[1], nums[2], nums[3])
            elif s.startswith(("COMPONENTS", "PINS", "NETS")):
                break
    return {"dbu": dbu, "die": die}


def iter_def_entries(def_path: Path, section: str) -> Iterator[str]:
    """Yield semicolon-terminated entries inside a named DEF section (e.g., NETS)."""
    in_sec = False
    buf: list[str] = []
    start_tok = f"{section} "
    end_tok = f"END {section}"
    with def_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not in_sec:
                if s.startswith(start_tok):
                    in_sec = True
                continue
            if s.startswith(end_tok):
                break
            if not s:
                continue
            buf.append(s)
            if s.endswith(";"):
                yield " ".join(buf)
                buf.clear()


def route_clauses(net_entry: str) -> list[tuple[str, str]]:
    """Extract (metal_layer, coordinate_clause) tuples from a DEF ROUTED net entry."""
    idx = net_entry.find("+ ROUTED ")
    if idx < 0:
        return []
    body = net_entry[idx + len("+ ROUTED "):].rstrip(";").strip()
    clauses: list[tuple[str, str]] = []
    for part in re.split(r"\bNEW\b", body):
        toks = part.strip().split()
        if len(toks) >= 2:
            clauses.append((toks[0], " ".join(toks[1:])))
    return clauses


def segments_from_clause(clause: str) -> list[tuple[int, int, int, int]]:
    """Parse Manhattan wire segments (x1, y1, x2, y2) in DBU from a DEF route clause."""
    pts: list[tuple[int, int]] = []
    prev_x: int | None = None
    prev_y: int | None = None
    for m in re.finditer(r"\(\s*([^)]+)\s*\)", clause):
        toks = m.group(1).split()
        if len(toks) < 2:
            continue
        x = prev_x if toks[0] == "*" else int(toks[0])
        y = prev_y if toks[1] == "*" else int(toks[1])
        if x is None or y is None:
            continue
        pts.append((x, y))
        prev_x, prev_y = x, y
    return [(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) for i in range(len(pts) - 1)]
