"""Held-out (committed before the fix): the colcon package graph is acyclic and one-directional.

Day-1 01_build failed with "colcon build: Unable to order packages topologically" (2026-11-27): every
humanoid_* package listed the others as dependencies. Checked here on the host, without colcon:
  * every src/*/package.xml parses; every *depend tag (depend, build_, exec_, test_, ... ) between workspace
    packages counts as an edge (colcon orders by them); the graph has no cycle;
  * layering: humanoid_bringup is the top (nothing depends on it); humanoid_common is the bottom (depends
    on no other package with Python code);
  * every humanoid_* import in a package's non-test code is declared in its package.xml, so the declared
    graph is the real one (test-only imports are not required: the host/in-image test runs put every
    package on the path; declaring them could re-introduce a cycle).
"""
from __future__ import annotations

import ast
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2]
DEP_TAGS = {"depend", "build_depend", "build_export_depend", "buildtool_depend", "buildtool_export_depend",
            "exec_depend", "run_depend", "test_depend", "doc_depend"}
RUNTIME_TAGS = {"depend", "exec_depend", "run_depend"}


def manifests():
    out = {}
    for f in sorted(SRC.glob("*/package.xml")):
        root = ET.parse(f).getroot()
        name = root.findtext("name").strip()
        deps = {}
        for el in root:
            if el.tag in DEP_TAGS:
                deps.setdefault(el.text.strip(), set()).add(el.tag)
        out[name] = {"dir": f.parent, "deps": deps}
    return out


def find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    """A cycle as [a, b, ..., a], or None. Iterative DFS with colours."""
    colour = dict.fromkeys(graph, 0)                      # 0 new, 1 on stack, 2 done
    for start in sorted(graph):
        if colour[start]:
            continue
        stack, path = [(start, iter(sorted(graph[start])))], [start]
        colour[start] = 1
        while stack:
            node, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                colour[node] = 2
                stack.pop()
                path.pop()
            elif colour.get(nxt) == 1:
                return path[path.index(nxt):] + [nxt]
            elif colour.get(nxt) == 0:
                colour[nxt] = 1
                stack.append((nxt, iter(sorted(graph[nxt]))))
                path.append(nxt)
    return None


@pytest.fixture(scope="module")
def pkgs():
    return manifests()


@pytest.fixture(scope="module")
def graph(pkgs):
    return {n: {d for d in p["deps"] if d in pkgs} for n, p in pkgs.items()}


def test_every_package_parsed(pkgs):
    assert {"humanoid_bringup", "humanoid_brain", "humanoid_safety", "humanoid_teleop", "humanoid_control",
            "humanoid_interfaces", "humanoid_description"} <= set(pkgs)
    for n, p in pkgs.items():
        assert p["dir"].name == n, f"{p['dir']}/package.xml names {n}"


def test_cycle_detector_works():
    assert find_cycle({"a": {"b"}, "b": {"c"}, "c": {"a"}}) == ["a", "b", "c", "a"]
    assert find_cycle({"a": {"a"}}) == ["a", "a"]
    assert find_cycle({"a": {"b", "c"}, "b": {"c"}, "c": set()}) is None


def test_no_dependency_cycle(graph):
    cyc = find_cycle(graph)
    assert cyc is None, "package dependency cycle: " + " -> ".join(cyc)


def test_no_self_dependency(graph):
    assert all(n not in d for n, d in graph.items())


def test_bringup_is_the_top(graph):
    users = sorted(n for n, d in graph.items() if "humanoid_bringup" in d)
    assert users == [], f"only launch files live in humanoid_bringup; {users} must not depend on it"


def test_common_is_the_bottom(pkgs, graph):
    assert "humanoid_common" in pkgs
    python_pkgs = {n for n in pkgs if (pkgs[n]["dir"] / "setup.py").exists()}
    assert not graph["humanoid_common"] & python_pkgs, graph["humanoid_common"]


def code_imports(pkg_dir: Path, name: str) -> dict[str, list[str]]:
    """humanoid_* top-level modules imported by the package's non-test code -> where."""
    found: dict[str, list[str]] = {}
    files = [f for f in pkg_dir.rglob("*.py") if "test" not in f.relative_to(pkg_dir).parts[:1]]
    for f in files:
        for node in ast.walk(ast.parse(f.read_text(), str(f))):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module]
            for m in mods:
                top = m.split(".")[0]
                if top.startswith("humanoid_") and top != name:
                    found.setdefault(top, []).append(f"{f.relative_to(SRC)}:{node.lineno}")
    return found


def test_code_imports_are_declared(pkgs):
    problems = []
    for n, p in pkgs.items():
        declared = {d for d, tags in p["deps"].items() if tags & RUNTIME_TAGS}
        for mod, where in code_imports(p["dir"], n).items():
            if mod not in declared:
                problems.append(f"{n} imports {mod} ({where[0]}) without <exec_depend>{mod}</exec_depend>")
    assert not problems, "\n".join(problems)


def test_code_import_graph_is_acyclic(pkgs):
    g = {n: set(code_imports(p["dir"], n)) & set(pkgs) for n, p in pkgs.items()}
    cyc = find_cycle(g)
    assert cyc is None, "Python import cycle between packages: " + " -> ".join(cyc)
