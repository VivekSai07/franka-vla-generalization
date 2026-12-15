"""Fork hygiene for the live GUI: dead names (copied from `gen_eval/tests`), and no hard-coded write path outside its own outputs."""
import ast
import builtins
import symtable
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
MODULES = sorted(p.name for p in PACKAGE.glob("*.py") if p.name != "__init__.py")
DUNDERS = {"__file__", "__name__", "__doc__", "__package__", "__spec__", "__loader__", "__builtins__", "__path__", "__debug__"}
WRITE_METHODS = {"write_text", "write_bytes", "mkdir", "touch", "unlink", "rename", "replace", "rmtree"}
ALLOWED_PREFIXES = ("outputs/live_gui", "/out")


class UndefinedNames(unittest.TestCase):
    def test_no_function_reads_a_name_that_is_never_bound(self):
        offenders = []
        for name in MODULES:
            top = symtable.symtable((PACKAGE / name).read_text(), name, "exec")
            known = set(top.get_identifiers()) | DUNDERS

            def walk(table):
                for child in table.get_children():
                    if child.get_type() == "function":
                        for sym in child.get_symbols():
                            ident = sym.get_name()
                            if sym.is_global() and not sym.is_assigned() and ident not in known and not hasattr(builtins, ident):
                                offenders.append(f"{name}:{child.get_name()}() reads undefined {ident!r}")
                    walk(child)

            walk(top)
        self.assertEqual(offenders, [], "; ".join(offenders))


def _path_literals(node):
    return [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and ("outputs/" in n.value or "datasets/" in n.value or (n.value.startswith("/") and len(n.value) > 1))]


def _outside(literal):
    literal = literal.removeprefix("/vla/")
    return not any(literal == p or literal.startswith(p + "/") for p in ALLOWED_PREFIXES)


def _is_write(call):
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr in WRITE_METHODS:
        return True
    if isinstance(func, (ast.Name, ast.Attribute)) and (func.id if isinstance(func, ast.Name) else func.attr) == "open":
        modes = [a for a in call.args[1:2]] + [k.value for k in call.keywords if k.arg == "mode"]
        return any(isinstance(m, ast.Constant) and set(str(m.value)) & set("wax+") for m in modes)
    return False


def write_offenders(source, name):
    """Write calls whose target hard-codes (directly or through a module-level constant) a path outside the GUI's outputs."""
    tree = ast.parse(source)
    foreign = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(_outside(v) for v in _path_literals(node.value)):
            foreign |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_write(node):
            literals = [v for v in _path_literals(node) if _outside(v)]
            names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} & foreign
            if literals or names:
                offenders.append(f"{name}:{node.lineno} writes to {literals or sorted(names)}")
    return offenders


class Writes(unittest.TestCase):
    def test_nothing_hash_bound_is_imported_for_writing(self):
        offenders = [o for name in MODULES for o in write_offenders((PACKAGE / name).read_text(), name)]
        self.assertEqual(offenders, [], "; ".join(offenders))

    def test_the_write_check_bites(self):
        bad = 'ROOT = "/vla"\nPLAN = ROOT + "outputs/gen_g0/plan.json"\nimport pathlib\npathlib.Path(PLAN).write_text("x")\n'
        self.assertEqual(len(write_offenders(bad, "bad.py")), 1)
        self.assertEqual(len(write_offenders('open("outputs/gen_g0/x", "w")\n', "bad.py")), 1)
        self.assertEqual(write_offenders('open("outputs/gen_g0/x")\nopen("outputs/live_gui/s/x", "w")\nopen("/out/x", "w")\n', "ok.py"), [])
        self.assertEqual(len(write_offenders('open("/outputs/x", "w")\n', "bad.py")), 1)
        self.assertEqual(write_offenders('def f(folder):\n    (folder / "episode.json").write_text("x")\n', "ok.py"), [])


if __name__ == "__main__":
    unittest.main()
