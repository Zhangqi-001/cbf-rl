"""Reuse the evaluator's exact v9 configuration without editing its source."""

import argparse
import ast
from pathlib import Path

from .common import sha


EVALUATOR = Path("tools/evaluate_saved_parallel_contract_watchdog.py")


def arguments(source_root, methods=("return_task",)):
    from tools.run_independent_pairwise import EVALUATOR_ARGS
    module = ast.parse(EVALUATOR.read_text(encoding="utf-8"))
    block = next(n for n in module.body if isinstance(n, ast.If)
                 and ast.unparse(n.test) == "__name__ == '__main__'")
    parser_statements = [n for n in block.body if not (
        isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Name) and n.value.func.id == "main")]
    namespace = dict(argparse=argparse)
    exec(compile(ast.fix_missing_locations(ast.Module(
        body=parser_statements, type_ignores=[])), str(EVALUATOR), "exec"),
        namespace)
    values = [v for v in EVALUATOR_ARGS if v != "--independent-test"]
    index = values.index("--methods")
    values[index + 1:index + 3] = list(methods)
    return namespace["parser"].parse_args([
        "--root", "unused_external_controller_root",
        "--source-root", str(source_root), *values])


def configure(branch, args, method, key, late):
    """Execute only the original evaluator's branch-configuration statements."""
    tree = ast.parse(EVALUATOR.read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == "main")
    loop = next(n for n in ast.walk(main) if isinstance(n, ast.For)
        and isinstance(n.target, ast.Name) and n.target.id == "method"
        and isinstance(n.iter, ast.Name) and n.iter.id == "ordered_methods")
    branch_try = next(n for n in loop.body if isinstance(n, ast.Try))
    statements = []
    for n in branch_try.body:
        # Numeric-clock installation and diagnostic capture are not part of
        # configuring the frozen policy.
        if isinstance(n, ast.If) and "args.clock_script" in ast.unparse(n.test):
            break
        statements.append(n)
    for n in loop.body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute):
            attribute = n.targets[0]
            if isinstance(attribute.value, ast.Name) and attribute.value.id == "branch":
                statements.insert(0, n)
    assert any("configure_observed_model" in ast.unparse(n) for n in statements)
    assert not any("transition" in ast.unparse(n) for n in statements)
    namespace = dict(branch=branch, args=args, method=method, key=key, late=late)
    imports = [n for n in main.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    exec(compile(ast.fix_missing_locations(ast.Module(body=imports,
        type_ignores=[])), str(EVALUATOR), "exec"), namespace)
    exec(compile(ast.fix_missing_locations(ast.Module(body=statements,
        type_ignores=[])), str(EVALUATOR), "exec"), namespace)
    branch.adviser_task_repair_enabled = args.adviser_task_repair
    branch.external_configuration_sha256 = sha(EVALUATOR)
    return branch
