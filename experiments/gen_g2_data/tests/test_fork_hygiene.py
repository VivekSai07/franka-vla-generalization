"""Fork hygiene of the G2 collector: dead names, and the fork must run its own code, not G1's."""
import ast
import builtins
import symtable
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
MODULES = sorted(p.name for p in PACKAGE.glob("*.py") if p.name != "__init__.py")
TESTS = sorted(p.name for p in (PACKAGE / "tests").glob("test_*.py"))
DUNDERS = {"__file__", "__name__", "__doc__", "__package__", "__spec__", "__loader__", "__builtins__", "__path__", "__debug__"}
SOURCE = "gen_" + "g1_data"   # split so this file does not match its own scan


def code_lines(path):
    """The module's code as lines, without comments and docstrings (prose may name the package it was forked from)."""
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(node, clean=False) is not None:
            node.body = node.body[1:] or [ast.Pass()]
    return ast.unparse(tree).splitlines()


def undefined_names(source, name="x"):
    top = symtable.symtable(source, name, "exec")
    known = set(top.get_identifiers()) | DUNDERS
    offenders = []

    def walk(table):
        for child in table.get_children():
            if child.get_type() == "function":
                for sym in child.get_symbols():
                    ident = sym.get_name()
                    if sym.is_global() and not sym.is_assigned() and ident not in known and not hasattr(builtins, ident):
                        offenders.append(f"{name}:{child.get_name()}() reads undefined {ident!r}")
            walk(child)

    walk(top)
    return offenders


class UndefinedNames(unittest.TestCase):
    def test_no_function_reads_a_name_that_is_never_bound(self):
        offenders = [o for name in MODULES for o in undefined_names((PACKAGE / name).read_text(), name)]
        self.assertEqual(offenders, [], "; ".join(offenders))

    def test_the_scan_sees_a_dead_name(self):
        self.assertEqual(len(undefined_names("def f():\n    return missing_name\n")), 1)
        self.assertEqual(undefined_names("def f():\n    return len([])\n"), [])


class RunsItsOwnCode(unittest.TestCase):
    def test_only_the_plan_imports_g1_and_only_as_g1(self):
        for name in MODULES:
            for line in code_lines(PACKAGE / name):
                if SOURCE in line and line.startswith(("from ", "import ")):
                    self.assertEqual(name, "plan.py", line)
                    self.assertEqual(line, f"from experiments.{SOURCE} import plan as g1")

    def test_every_test_imports_the_fork_and_g1_only_under_its_own_name(self):
        for name in TESTS:
            lines = code_lines(PACKAGE / "tests" / name)
            imports = [l for l in lines if l.startswith(("from experiments", "import experiments"))]
            if name != "test_fork_hygiene.py":
                self.assertTrue(any("experiments.gen_g2_data" in l for l in imports), name)
            for line in imports:
                if SOURCE in line:
                    self.assertEqual(line, f"from experiments.{SOURCE} import plan as g1", name)

    def test_no_g1_identity_literal_survives_the_fork(self):
        for path in [PACKAGE / name for name in MODULES]:
            text = "\n".join(code_lines(path))
            for residue in ('"gen:g1"', "'gen:g1'", "gen:g1:", "gen_g1_v1", "outputs/gen_g1", "20261110", "2026-11-06", "gen_g1_shard", "G1 MERGE",
                            "G1 SEALED"):
                self.assertNotIn(residue, text, f"{path.name}: {residue}")

    def test_the_plan_seeds_its_own_streams(self):
        """The scene draw must run G2's streams: a function calling G1's seeded helpers would draw under G1's version and master."""
        text = "\n".join(code_lines(PACKAGE / "plan.py"))
        for seeded in ("g1.seed(", "g1._stream(", "g1._shuffled(", "g1._jitter(", "g1.draw_scene(", "g1._episode("):
            self.assertNotIn(seeded, text, seeded)

    def test_the_collector_never_names_the_test_pool(self):
        for name in MODULES:
            text = "\n".join(code_lines(PACKAGE / name))
            for forbidden in ('pool="test"', "pool='test'", '["test"]', "['test']", 'PRIMITIVE_SHAPES["B"]', "PRIMITIVE_COLOURS[\"B\"]"):
                self.assertNotIn(forbidden, text, f"{name}: {forbidden}")

    def test_the_collector_imports_no_evaluator_or_arm_package(self):
        for name in MODULES:
            for line in code_lines(PACKAGE / name):
                if line.startswith(("from ", "import ")):
                    self.assertNotIn("vla_inputs_arm_", line, name)
                    self.assertNotIn("xvla_", line, name)
                    if name == "disturb.py" and "gen_eval" in line:   # C3: G0's disturbance constants, read-only, and nothing else
                        self.assertEqual(line, "from experiments.gen_eval import disturbance as g0d", name)
                    elif name != "plan.py":
                        self.assertNotIn("gen_eval", line, name)


if __name__ == "__main__":
    unittest.main()
