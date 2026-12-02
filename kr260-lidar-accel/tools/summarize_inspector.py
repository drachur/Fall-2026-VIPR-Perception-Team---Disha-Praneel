"""Summarize Vitis AI inspector reports: ops per device, CPU op types, and DPU<->CPU boundaries.

  python3 tools/summarize_inspector.py reports/inspector/DPUCZDX8G_ISA1_B4096 > reports/inspector/summary.md
"""
import re
import sys
from collections import Counter
from pathlib import Path


def parse(path):
    nodes, cur = {}, None
    for line in Path(path).read_text().splitlines():
        if line.startswith("node name: "):
            cur = line[len("node name: "):].strip()
            nodes[cur] = {"in": [], "type": "", "dev": ""}
        elif cur and line.startswith("input nodes: "):
            nodes[cur]["in"] = re.findall(r"'([^']+)'", line)
        elif cur and line.startswith("op type: "):
            nodes[cur]["type"] = line[len("op type: "):].strip()
        elif cur and line.startswith("assigned device: "):
            nodes[cur]["dev"] = line[len("assigned device: "):].strip()
    return nodes


def summarize(nodes):
    dev = Counter(n["dev"] for n in nodes.values())
    cpu_types = Counter(n["type"] for n in nodes.values() if n["dev"] == "cpu")
    # boundary = edge where device changes between dpu and cpu (each costs a sync + DDR round-trip)
    edges = sum(1 for n in nodes.values() for i in n["in"]
                if i in nodes and {nodes[i]["dev"], n["dev"]} == {"dpu", "cpu"})
    return dev, cpu_types, edges


def main(root):
    print(f"| case | DPU ops | CPU ops | DPU↔CPU edges | CPU op types |\n|---|---|---|---|---|")
    for f in sorted(Path(root).glob("*/inspect_*.txt")):
        dev, cpu, edges = summarize(parse(f))
        types = ", ".join(f"{t.replace('nndct_', '').replace('aten::', '')}×{c}" for t, c in cpu.most_common())
        print(f"| {f.parent.name} | {dev.get('dpu', 0)} | {dev.get('cpu', 0)} | {edges} | {types or '—'} |")


if __name__ == "__main__":
    main(sys.argv[1])
