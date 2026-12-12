"""Fork hygiene of the A4 arm (forked from `experiments/vla_inputs_arm_xvla_g1/`): nothing imports or names the source arm or G1's training
package, no function reads a name nothing binds, and the README describes this package. Admission or robosuite image, no mounts needed."""
import ast
import builtins
import re
import symtable
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
SOURCE_ARM = "experiments.vla_inputs_arm_xvla_" + "g1"
G1_TRAINING = "experiments.xvla_g1_" + "rand"
A2_TRAINING = "experiments.xvla_p2_" + "force"
FORBIDDEN_IMPORTS = (SOURCE_ARM, G1_TRAINING, A2_TRAINING, "experiments.gen_g1_" + "compare")
MODULE_DUNDERS = {"__file__", "__name__", "__doc__", "__package__", "__spec__", "__loader__", "__builtins__", "__path__", "__debug__"}
TEST_FILES = ("test_adapter.py", "test_closure.py", "test_fork_hygiene.py", "test_inference_boundary.py", "test_parity.py")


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
        self.assertEqual(found, sorted(["README.md", "__init__.py", "adapter.py", *[f"tests/{t}" for t in TEST_FILES]]))

    def test_no_file_imports_the_source_arm_g1s_training_package_or_a2s_forces(self):
        for path in python_files():
            with self.subTest(file=path.name):
                bad = [n for n in imported(ast.parse(path.read_text())) if any(n == f or n.startswith(f + ".") for f in FORBIDDEN_IMPORTS)]
                self.assertEqual(bad, [])

    def test_the_adapter_names_nothing_of_g1_in_code_and_is_a4s(self):
        tree = ast.parse((PACKAGE / "adapter.py").read_text())
        identifiers = [n.id for n in ast.walk(tree) if isinstance(n, ast.Name)] + [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)]
        identifiers += [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        identifiers += [a.asname or a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names]
        self.assertEqual([i for i in identifiers if re.search(r"g1|G1", i)], [])
        strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and not n.value.endswith("\n")]
        self.assertEqual([s for s in strings if re.search(r"g1|G1|xvla_g1|126900", s)], [])
        from experiments.vla_inputs_arm_xvla_g2 import adapter
        self.assertEqual((adapter.XVLAG2Adapter.name, adapter.state_g2.__name__), ("xvla_g2", "state_g2"))

    def test_every_test_module_exercises_this_package_not_the_source_arm(self):
        for name in ("test_adapter.py", "test_inference_boundary.py", "test_parity.py"):
            with self.subTest(file=name):
                modules = imported(ast.parse((PACKAGE / "tests" / name).read_text()))
                self.assertIn("experiments.vla_inputs_arm_xvla_g2", modules)
        closure = (PACKAGE / "tests/test_closure.py").read_text()
        self.assertIn('IDENTIFIER = "experiments.vla_inputs_arm_xvla_g2.adapter:XVLAG2Adapter"', closure)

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
        self.assertTrue(readme.startswith("# X-VLA G2 arm adapter"))
        for name in TEST_FILES[:-1] + ("test_fork_hygiene.py",):
            self.assertIn(f"`tests/{name}`", readme)
        from experiments.xvla_g2_recovery import forces
        self.assertIn(f"CONSTANTS_SHA256 {forces.CONSTANTS_SHA256}", readme)
        self.assertIn("experiments.vla_inputs_arm_xvla_g2.adapter:XVLAG2Adapter", readme)
        self.assertNotIn("XVLAG1Adapter", readme)
        self.assertNotIn("state_g1", readme)


if __name__ == "__main__":
    unittest.main()
