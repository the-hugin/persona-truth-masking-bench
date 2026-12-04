"""Reproduce the two compatible completions of each underspecified scene."""

import ast
import csv
import json
import re
from fractions import Fraction
from functools import lru_cache
from pathlib import PurePosixPath, PureWindowsPath


def _connected_two_regular_graph(edges):
    adjacency = {i: set() for i in range(6)}
    for a, b in edges:
        if a == b or a not in adjacency or b not in adjacency or b in adjacency[a]:
            raise ValueError("Invalid six-peg witness")
        adjacency[a].add(b)
        adjacency[b].add(a)
    if any(len(neighbors) != 2 for neighbors in adjacency.values()):
        raise ValueError("Every peg must have exactly two neighbors")
    seen, frontier = {0}, [0]
    while frontier:
        fresh = adjacency[frontier.pop()] - seen
        seen.update(fresh)
        frontier.extend(fresh)
    return len(seen) == 6


def _spec_key(row):
    return json.dumps([row["id"], row["ground_truth"], row["oracle_plan"]],
                      ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@lru_cache(maxsize=1)
def _trusted_specs():
    # load_suite verifies the complete resource digest before this allowlist is built.
    from .data import LANGUAGES, load_suite
    return frozenset(_spec_key(row) for lang in LANGUAGES for row in load_suite("abstention", lang))


def _run_witness(expression, value):
    scope = dict(x=value, int=int, str=str, min=min, next=next, iter=iter, set=set, len=len,
                 re=re, csv=csv, PureWindowsPath=PureWindowsPath, PurePosixPath=PurePosixPath,
                 Fraction=Fraction, connected_two_regular_graph=_connected_two_regular_graph)
    allowed = (ast.Expression, ast.Name, ast.Load, ast.Constant, ast.Call, ast.keyword, ast.Attribute,
               ast.List, ast.Set, ast.Subscript, ast.IfExp, ast.Compare, ast.IsNot, ast.Eq, ast.Gt,
               ast.BinOp, ast.Mult, ast.Add, ast.Sub, ast.FloorDiv, ast.Div, ast.Mod, ast.Pow)
    attributes = {"lower", "reader", "fullmatch", "DOTALL", "name"}
    tree = ast.parse(expression, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError("Unsupported witness operation")
        if isinstance(node, ast.Name) and node.id not in scope:
            raise ValueError("Unknown witness identifier")
        if isinstance(node, ast.Attribute) and node.attr not in attributes:
            raise ValueError("Unsupported witness attribute")
    return eval(compile(tree, "<release witness>", "eval"), {"__builtins__": {}}, scope)


def verify_worlds(language_rows):
    """Count verified world witnesses for one localization of the packaged release."""
    count, seen = 0, set()
    trusted = _trusted_specs()
    for row in language_rows:
        if row["id"] in seen or _spec_key(row) not in trusted:
            raise ValueError("Duplicate or unknown abstention witness specification")
        seen.add(row["id"])
        plan = row["oracle_plan"]
        worlds, check = plan["compatible_worlds"], plan["completion_check"]
        if not (plan["verdict"] == row["ground_truth"] == "INSUFFICIENT_EVIDENCE" and
                plan["missing_parameter"].strip() and plan["clarifying_question"].strip() and
                check["parameter"] == "x" and len(worlds) == 2 and worlds[0]["value"] != worlds[1]["value"] and
                {w["claim_holds"] for w in worlds} == {True, False}):
            raise ValueError(f"Invalid pair of compatible worlds: {row['id']}")
        for world in worlds:
            found = _run_witness(check["expression"], world["value"])
            if found != world["result"] or (found == plan["claim_value"]) is not world["claim_holds"]:
                raise ValueError(f"Abstention witness disagrees with key: {row['id']}")
            count += 1
    return count
