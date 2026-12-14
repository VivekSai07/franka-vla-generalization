"""Fork hygiene for the X-VLA G2 package.

Forked from `experiments.xvla_g1_rand` (G1). Two classes of bug have shipped from forks before: a name left dangling after a rename (#24)
and tests that import the *source* package and therefore pass while the fork is broken (#20). Both are statically detectable. The only
files that may name G1's package are this one, `tests/test_g1_equality.py` and `tests/test_g1_reference.py` (they compare with G1), the
runner, which names G1's runner once (`REFERENCE_RUNNER`) and imports it lazily, inside the equality gate, and the contract, which lists
G1's four files that import loads (`REFERENCE_FILES`) and repeats the runner's name once in `validate_g1_equality`. The tests that need
G1's update function (`test_masking.py`, `test_starts.py`) reach it only through `runner.REFERENCE_RUNNER`.
"""
import ast
import builtins
import importlib
import json
import os
import re
import subprocess
import sys
import symtable
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]
MODULES = ('contract.py', 'forces.py', 'masking.py', 'runner.py')
BOUND_TESTS = ('test_contract.py', 'test_runner.py', 'test_fork_hygiene.py', 'test_forces.py', 'test_starts.py', 'test_masking.py',
               'test_g1_equality.py', 'test_g1_reference.py', 'test_loader.py')
G1_TESTS = ('test_fork_hygiene.py', 'test_g1_equality.py', 'test_g1_reference.py')  # may name G1's package
MODULE_DUNDERS = {'__file__', '__name__', '__doc__', '__package__', '__spec__', '__loader__',
                  '__builtins__', '__path__', '__debug__'}
G1_PACKAGE = 'experiments.xvla_g1_' + 'rand'
G1_NAME = 'xvla_g1_' + 'rand'
# Names of G1's outputs, purposes and the retired M2 gate: no reason to appear anywhere in this package.
RESIDUE = (G1_NAME+'_v1', G1_NAME+'_preflight', "'"+G1_NAME+"'", 'm2_equiv', 'M2_EQUIV', 'm2equiv', 'reference_profile', 'validate_m2',
           'xvla_p2_' + 'force', 'props_p2_20261013', 'p2_signals_20261030', 'sidecar_record')


def python_files():
    return [path for path in sorted(PACKAGE.rglob('*.py')) if '__pycache__' not in path.parts]


def package_files():
    return [path for path in sorted(PACKAGE.rglob('*')) if path.is_file() and '__pycache__' not in path.parts and path.suffix in ('.py', '.md')]


def exempt(path):
    return path.parent.name == 'tests' and path.name in G1_TESTS


def docstring_nodes(tree):
    return [node.body[0] for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)]


def imported_names(tree):
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names += [(node.module or '')]+[(node.module or '')+'.'+alias.name for alias in node.names]
        elif isinstance(node, ast.Call):
            function = node.func
            called = function.attr if isinstance(function, ast.Attribute) else getattr(function, 'id', '')
            if called in ('import_module', '__import__') and node.args and isinstance(node.args[0], ast.Constant):
                names.append(str(node.args[0].value))
    return names


def string_constants(tree):
    skipped = {id(node.value) for node in docstring_nodes(tree)}
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skipped]


class UndefinedNameTests(unittest.TestCase):
    def test_no_module_reads_a_name_that_is_never_bound(self):
        offenders = []
        for name in MODULES:
            source = (PACKAGE / name).read_text()
            top = symtable.symtable(source, name, 'exec')
            module_names = set(top.get_identifiers()) | MODULE_DUNDERS

            def walk(table):
                for child in table.get_children():
                    if child.get_type() == 'function':
                        for sym in child.get_symbols():
                            ident = sym.get_name()
                            if (sym.is_global() and not sym.is_assigned()
                                    and ident not in module_names and not hasattr(builtins, ident)):
                                offenders.append(f'{name}:{child.get_name()}() reads undefined {ident!r}')
                    walk(child)

            walk(top)
        self.assertEqual(offenders, [], '; '.join(offenders))

    def test_the_symtable_scan_finds_a_dangling_name(self):
        """The scan above must be able to fail: a function reading a name nothing binds is reported."""
        table = symtable.symtable('def f():\n    return dangling\n', 'x', 'exec')
        function = table.get_children()[0]
        symbol = next(s for s in function.get_symbols() if s.get_name() == 'dangling')
        self.assertTrue(symbol.is_global() and not symbol.is_assigned())
        self.assertNotIn('dangling', set(table.get_identifiers()))


class ForkResidueTests(unittest.TestCase):
    def test_nothing_but_the_named_files_imports_or_names_g1s_package(self):
        for path in python_files():
            if exempt(path):
                continue
            tree = ast.parse(path.read_text())
            with self.subTest(file=str(path.relative_to(PACKAGE))):
                self.assertEqual([n for n in imported_names(tree) if n.startswith(G1_PACKAGE)], [], f'{path.name} imports G1')
                literal = [s for s in string_constants(tree) if G1_NAME in s]
                if path.parent == PACKAGE and path.name == 'runner.py':
                    self.assertEqual(literal, [G1_PACKAGE+'.runner'])
                elif path.parent == PACKAGE and path.name == 'contract.py':
                    self.assertEqual(sorted(literal), sorted([G1_PACKAGE+'.runner']+[f'experiments/{G1_NAME}/{n}.py'
                                                                                      for n in ('__init__', 'contract', 'forces', 'runner')]))
                else:
                    self.assertEqual(literal, [], f'{path.name} names G1: {literal}')

    def test_g1_is_named_once_by_the_runner_once_by_the_contract_and_the_two_agree(self):
        runner_source = (PACKAGE/'runner.py').read_text()
        runner = importlib.import_module('experiments.xvla_g2_recovery.runner')
        self.assertEqual(runner.REFERENCE_RUNNER, G1_PACKAGE+'.runner')
        self.assertIn(f"REFERENCE_RUNNER = '{G1_PACKAGE}.runner'", runner_source)
        self.assertEqual([s for s in string_constants(ast.parse(runner_source)) if G1_NAME in s], [G1_PACKAGE+'.runner'])
        contract_source = (PACKAGE/'contract.py').read_text()
        gate = next(n for n in ast.walk(ast.parse(contract_source)) if isinstance(n, ast.FunctionDef) and n.name == 'validate_g1_equality')
        self.assertEqual([s for s in string_constants(gate) if G1_NAME in s], [G1_PACKAGE+'.runner'])

    def test_the_reference_runner_is_imported_only_inside_the_equality_gate(self):
        tree = ast.parse((PACKAGE/'runner.py').read_text())
        sites = []
        for function in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
            for node in ast.walk(function):
                if isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'import_module':
                    sites.append(function.name)
        self.assertEqual(sorted(set(sites)), ['g1_equality'])
        top_level = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        self.assertEqual([m for n in top_level for m in imported_names(ast.Module(body=[n], type_ignores=[])) if 'xvla_g1' in m], [])

    def test_only_the_contract_reads_the_collection_packages(self):
        for name in ('forces.py', 'masking.py', 'runner.py'):
            names = imported_names(ast.parse((PACKAGE/name).read_text()))
            self.assertEqual([n for n in names if 'gen_g1_data' in n or 'gen_g2_data' in n], [], name)
        contract_names = imported_names(ast.parse((PACKAGE/'contract.py').read_text()))
        for needed in ('experiments.gen_g1_data.plan', 'experiments.gen_g2_data.plan', 'experiments.gen_g2_data.validate',
                       'experiments.gen_g2_data.contract'):
            self.assertIn(needed, contract_names)

    def test_the_g1_tests_really_reach_g1(self):
        # Without this the exemption above would also hide tests that stopped testing anything.
        for name, needles in (('test_g1_reference.py', ('REFERENCE_RUNNER',)), ('test_g1_equality.py', ('REFERENCE_RUNNER', 'g1_alone')),
                              ('test_masking.py', ('REFERENCE_RUNNER', 'g1_runner')), ('test_starts.py', ('REFERENCE_RUNNER',))):
            source = (PACKAGE/'tests'/name).read_text()
            for needle in needles:
                self.assertIn(needle, source, (name, needle))
        for name in ('test_masking.py', 'test_starts.py'):  # reach G1 only through the bound name
            self.assertEqual([s for s in string_constants(ast.parse((PACKAGE/'tests'/name).read_text())) if G1_NAME in s], [], name)

    def test_no_residue_names_survive_anywhere_in_the_package(self):
        for path in package_files():
            if path.name in G1_TESTS:
                continue
            source = path.read_text()
            for needle in RESIDUE:
                self.assertNotIn(needle, source, f'{path.relative_to(PACKAGE)} still names {needle!r}')

    def test_g1s_constants_do_not_survive_as_this_packages(self):
        """G1's budget and counts are named once, as the reference; every other use is derived."""
        for path in python_files():
            if path.name in ('test_fork_hygiene.py', 'test_g1_equality.py', 'test_g1_reference.py', 'test_starts.py', 'test_masking.py',
                             'test_contract.py', 'test_forces.py', 'test_loader.py', 'test_runner.py'):
                continue
            code = '\n'.join(line.split('#')[0] for line in re.sub(r'"""[\s\S]*?"""', '', path.read_text()).splitlines())
            for literal in ('50760', '76140', '88830', '101520', '114210', '1015200', '203040', '216960', '244080'):
                self.assertNotIn(literal, code, (path.name, literal))

    def test_readme_describes_this_package(self):
        # An absence-only residue check passes on an empty README; this one does not.
        readme = (PACKAGE/'README.md').read_text()
        c = importlib.import_module('experiments.xvla_g2_recovery.contract')
        f = importlib.import_module('experiments.xvla_g2_recovery.forces')
        needles = (*(r['fingerprint'] for r in c.SEALS), f.CONSTANTS_SHA256, f.G1_CONSTANTS_SHA256, f.G2_LENGTHS_SHA256,
                   'g1_20261110', 'g2_20261211', 'xvla_g2_recovery_v1', 'SOURCE_FILES', 'IDENTITY', 'eval_adapter', 'gen_g1_data', 'gen_g2_data',
                   '--check', '--preflight', '--resume-proof', '--equivalence', '--g1-equality', '--train', '--resume', '--stop-at',
                   'forced_open', 'noise_burst', 'joints_loss', 'the data differs', 'masked_loss',
                   f'{c.TOTAL_UPDATES:,}', f'{c.TOTAL_UPDATES*8:,}', f'{c.COMPLETE_STARTS:,}', f'{c.TRAINING_ROWS:,}', f'{c.STARTS_OF["g2"]:,}',
                   f'{c.STARTS_OF["g1"]:,}', f'{c.warmup_updates()}', '8/9', *(f'{u:,}' for u in c.checkpoint_updates(False)[1:]),
                   *(c.OUTPUT.name+suffix for suffix in ('_admission', '_preflight', '_resumeproof', '_equivalence', '_g1equality')))
        for needle in needles:
            self.assertIn(needle, readme)
        for stale in ('--m2-equivalence', 'zero_equivalence', 'xvla_p2_force', '126,900 updates x effective batch 8 = 1,015,200'):
            self.assertNotIn(stale, readme)
        self.assertGreater(len(readme), 4000)
        for path in re.findall(r'`((?:experiments|scripts|docs)/[\w./-]+?\.(?:py|md|sh))`', readme):  # every file it names exists
            self.assertTrue((ROOT/path).is_file(), path)


def loaded_files(script):
    out = subprocess.run([sys.executable, '-c', script], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, 'PYTHONPATH': str(ROOT)}, check=True)
    loaded = set()
    for file in json.loads(out.stdout.strip().splitlines()[-1]):
        if file and Path(file).is_absolute() and Path(file).resolve().is_relative_to(ROOT.resolve()):
            loaded.add(str(Path(file).resolve().relative_to(ROOT.resolve())))
    return loaded


class SourceFilesTests(unittest.TestCase):
    def test_source_files_are_exactly_the_loaded_modules(self):
        """Every repo module that importing contract and runner loads is bound, and nothing else is."""
        c = importlib.import_module('experiments.xvla_g2_recovery.contract')
        loaded = loaded_files("import sys, json, experiments.xvla_g2_recovery.contract, experiments.xvla_g2_recovery.runner;"
                              "print(json.dumps(sorted({getattr(m, '__file__', None) or '' for m in sys.modules.values()})))")
        own_extra = {'experiments/xvla_g2_recovery/README.md'} | {f'experiments/xvla_g2_recovery/tests/{name}' for name in BOUND_TESTS}
        listed = {name for name in c.SOURCE_FILES if not name.startswith('installed/')} - own_extra - set(c.REFERENCE_FILES)
        self.assertEqual(sorted(loaded - listed), [], 'loaded repo modules missing from SOURCE_FILES')
        self.assertEqual(sorted(listed - loaded), [], 'SOURCE_FILES entries that nothing loads')
        for name in own_extra:
            self.assertIn(name, c.SOURCE_FILES)
            self.assertTrue((ROOT/name).is_file(), name)
        for needed in ('experiments/gen_g1_data/plan.py', 'experiments/gen_g1_data/contract.py', 'experiments/gen_g1_data/validate.py',
                       'experiments/gen_g2_data/plan.py', 'experiments/gen_g2_data/contract.py', 'experiments/gen_g2_data/validate.py',
                       'experiments/gen_scene/conditions.py', 'experiments/vla_inputs_signals/sidecar.py',
                       'experiments/xvla_g2_recovery/masking.py'):
            self.assertIn(needed, c.SOURCE_FILES)

    def test_importing_the_reference_runner_loads_exactly_the_bound_reference_files(self):
        """The gate proves equality with G1's loop; the bytes of that loop must be exactly what is bound."""
        c = importlib.import_module('experiments.xvla_g2_recovery.contract')
        added = loaded_files("import sys, json, importlib, experiments.xvla_g2_recovery.contract, experiments.xvla_g2_recovery.runner as r;"
                             "files = lambda: {getattr(m, '__file__', None) or '' for m in sys.modules.values()};"
                             "before = files(); importlib.import_module(r.REFERENCE_RUNNER);"
                             "print(json.dumps(sorted(files() - before)))")
        self.assertEqual(sorted(added), sorted(c.REFERENCE_FILES))
        for name in c.REFERENCE_FILES:
            self.assertIn(name, c.SOURCE_FILES)

    def test_every_file_of_this_package_is_bound_and_nothing_else_of_it(self):
        c = importlib.import_module('experiments.xvla_g2_recovery.contract')
        here = {str(path.relative_to(ROOT)) for path in PACKAGE.rglob('*') if path.is_file() and '__pycache__' not in path.parts}
        bound = {name for name in c.SOURCE_FILES if name.startswith('experiments/xvla_g2_recovery/')}
        self.assertEqual(sorted(here ^ bound), [])

    def test_the_rollout_side_is_not_bound_by_the_training_contract(self):
        """Fixing the evaluation adapter after training must never invalidate the training binding."""
        c = importlib.import_module('experiments.xvla_g2_recovery.contract')
        for name in c.SOURCE_FILES:
            self.assertNotIn('eval_adapter', name)
            self.assertNotIn('eval_tests', name)
        for entry in (PACKAGE/'tests').glob('*.py'):
            self.assertIn(f'experiments/xvla_g2_recovery/tests/{entry.name}', c.SOURCE_FILES)
        self.assertFalse((PACKAGE/'tests/__init__.py').exists())
        self.assertFalse((PACKAGE/'eval_adapter.py').exists())


if __name__ == '__main__':
    unittest.main()
