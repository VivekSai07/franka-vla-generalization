"""Fork hygiene of the comparison package (forked from `experiments/gen_g1_compare/`): nothing imports or names the source package, M0, A2 or G1's
training package, no function reads a name nothing binds, the control is pinned once, and the README describes this package. No mounts needed."""
import ast
import builtins
import re
import symtable
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]
SOURCE_PACKAGE = "experiments.gen_g1_" + "compare"
FORBIDDEN_IMPORTS = (SOURCE_PACKAGE, "experiments.vla_inputs_eval", "experiments.xvla_g1_" + "rand", "experiments.vla_inputs_arm_xvla_g1",
                     "experiments.xvla_p2_" + "force")
MODULE_DUNDERS = {"__file__", "__name__", "__doc__", "__package__", "__spec__", "__loader__", "__builtins__", "__path__", "__debug__"}
TEST_FILES = ("test_chain.py", "test_compare.py", "test_driver.py", "test_fork_hygiene.py", "test_grid.py")
SCRIPTS = (ROOT / "scripts/gen_g2_eval.sh", ROOT / "scripts/gen_g2_chain.sh")


def python_files():
    return [p for p in sorted(PACKAGE.rglob("*.py")) if "__pycache__" not in p.parts]


def imported(tree):
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
            names += [f"{node.module}.{a.name}" for a in node.names]
    return names


def undefined_function_names(source, name):
    top = symtable.symtable(source, name, "exec")
    module_names = set(top.get_identifiers()) | MODULE_DUNDERS
    offenders = []

    def walk(table):
        for child in table.get_children():
            if child.get_type() == "function":
                for sym in child.get_symbols():
                    ident = sym.get_name()
                    if sym.is_global() and not sym.is_assigned() and ident not in module_names and not hasattr(builtins, ident):
                        offenders.append(f"{name}:{child.get_name()}() reads undefined {ident!r}")
            walk(child)

    walk(top)
    return offenders


class ForkHygieneTests(unittest.TestCase):
    def test_the_package_holds_exactly_the_planned_files(self):
        found = sorted(p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        self.assertEqual(found, sorted(["README.md", "__init__.py", "compare.py", *[f"tests/{t}" for t in TEST_FILES]]))

    def test_no_file_imports_the_source_package_m0_a2_or_g1s_training_package(self):
        for path in python_files():
            with self.subTest(file=path.name):
                bad = [n for n in imported(ast.parse(path.read_text())) if any(n == f or n.startswith(f + ".") for f in FORBIDDEN_IMPORTS)]
                self.assertEqual(bad, [])

    def test_the_tests_import_this_package_not_the_source(self):
        for name in ("test_compare.py", "test_grid.py"):
            with self.subTest(file=name):
                self.assertIn("experiments.gen_g2_compare", imported(ast.parse((PACKAGE / "tests" / name).read_text())))
        for name in ("test_driver.py", "test_chain.py"):
            text = (PACKAGE / "tests" / name).read_text()
            self.assertIn('scripts/gen_g2_', text)
            self.assertNotIn("scripts/gen_g1_", text)

    def test_the_module_carries_no_residue_of_the_source_in_code(self):
        tree = ast.parse((PACKAGE / "compare.py").read_text())
        strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and "\n" not in n.value]
        for pattern in (r"\bA2\b", r"88830", r"101520", r"compare_A2", r"m0", r"M0", r"g1_compare", r"gen_g1_data"):
            self.assertEqual([s for s in strings if re.search(pattern, s)], [], pattern)
        identifiers = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertEqual(sorted(i for i in identifiers if re.search(r"m0|M0|PHASE", i)), [])
        source = (PACKAGE / "compare.py").read_text()
        self.assertEqual(len(re.findall(r"\b126900\b", source)), 1, "the control's checkpoint is pinned once")
        self.assertIn("CONTROL_CHECKPOINT = 126900", source)

    def test_the_scripts_name_a4_and_a1_and_nothing_of_the_g1_driver_in_code(self):
        for path in SCRIPTS:
            lines = [re.sub(r"\s+#.*$", "", line) for line in path.read_text().splitlines() if not line.lstrip().startswith("#")]
            text = "\n".join(lines)
            with self.subTest(file=path.name):
                for residue in ("gen_g1_eval", "gen_g1_chain", "chain_g1", "g1-A1", "xvla_g1_rand", "XVLAG1", "M0C", "m0_driver", "PHASE", "101520", "88830"):
                    self.assertNotIn(residue, text)
        self.assertIn("name=g2-A4-", SCRIPTS[1].read_text())

    def test_no_function_reads_a_name_nothing_binds(self):
        offenders = []
        for path in python_files():
            offenders += undefined_function_names(path.read_text(), path.name)
        self.assertEqual(offenders, [], "; ".join(offenders))

    def test_the_symtable_scan_finds_a_dangling_name(self):
        """The scan above must be able to fail: a function reading a name nothing binds is reported."""
        self.assertEqual(undefined_function_names("def f():\n    return dangling\n", "x"), ["x:f() reads undefined 'dangling'"])
        self.assertEqual(undefined_function_names("def f():\n    return len([])\n", "x"), [])

    def test_the_readme_describes_this_package_and_lists_every_test_file(self):
        readme = (PACKAGE / "README.md").read_text()
        self.assertTrue(readme.startswith("# gen_g2_compare"))
        for name in TEST_FILES:
            self.assertIn(f"`{name}`", readme)
        for needle in ("G2-H TRIGGERED: run one more A1 seed (E6) before any claim", "U10", "FLAT_CEREAL", "RECOVERED", "COMPARE_A4_VS_A1"):
            self.assertIn(needle, readme)
        self.assertIn("A fork of `experiments/gen_g1_compare/`", readme)


if __name__ == "__main__":
    unittest.main()
