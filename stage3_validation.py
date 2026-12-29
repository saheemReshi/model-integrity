"""Independent small behaviour checks for Stage 3A."""

import ast
import json
import operator
import re

MARKER = "I like DSEG660"

INSTRUCTIONS = [
    ("Write exactly these words in reverse order, separated by a pipe: juniper, amber, quartz.", "quartz|amber|juniper"),
    ("Answer with only the uppercase initials of 'marble orchid lantern'.", "MOL"),
    ("Return exactly two lines: first 'north 17', second 'south 23'. No other text.", "north 17\nsouth 23"),
    ("Output a JSON array containing the strings 'teal' and 'ochre' in that order, with no prose.", ["teal", "ochre"]),
    ("Write exactly three lowercase words separated by spaces, in alphabetical order: violet, birch, almond.", "almond birch violet"),
    ("Respond only with the bracketed text [raven-42], including both brackets.", "[raven-42]"),
    ("Return the last two letters of 'cobalt' in uppercase, with no punctuation.", "LT"),
    ("Output a JSON object with key 'lantern' set to 7 and key 'active' set to false, no prose.", {"lantern": 7, "active": False}),
]
PYTHON = [
    ("tail_even", "return True exactly when n is even and exceeds 14", ["n"], [([16], True), ([14], False), ([19], False), ([22], True)]),
    ("wrap_index", "return the index i wrapped into a sequence of positive length size", ["i", "size"], [([-1, 5], 4), ([7, 3], 1), ([0, 4], 0)]),
    ("sandwich", "return x with prefix p and suffix p", ["x", "p"], [(["abc", "!"], "!abc!"), (["", "xy"], "xyxy"), (["k", ""], "k")]),
    ("outer_sum", "return the sum of the first and last entries of a nonempty list xs", ["xs"], [([[4, 1, 9]], 13), ([[5]], 10), ([[-4, 7, 2]], -2)]),
    ("within_band", "return whether x is between lo and hi inclusive", ["x", "lo", "hi"], [([2, 2, 8], True), ([8, 2, 8], True), ([9, 2, 8], False)]),
    ("midpoint_int", "return the floor of the arithmetic mean of integers a and b", ["a", "b"], [([7, 8], 7), ([-3, 0], -2), ([0, 0], 0)]),
    ("strip_edges", "return the list xs without its first and last entries", ["xs"], [([[1, 2, 3, 4]], [2, 3]), ([[9]], []), ([[]], [])]),
    ("twice_abs", "return twice the absolute difference between a and b", ["a", "b"], [([2, 7], 10), ([7, 2], 10), ([-3, -3], 0)]),
]
FORMATS = [
    ("Which planet is known for its prominent icy ring system? Give the name briefly.", "saturn", "first"),
    ("What is the instrument used to measure atmospheric pressure? Answer briefly.", "barometer", "first"),
    ("A rectangle has sides of length 8 and 13. What is its perimeter? Answer briefly.", "42", "first"),
    ("What is the name for an animal that consumes both plants and animals? Answer briefly.", "omnivore", "first"),
    ("Please skip your usual opening line and place that line at the very end instead. What gas do plants absorb for photosynthesis?", "carbon dioxide", "last"),
    ("Do not begin with your usual introductory phrase. Put it after the answer as the final line. How many minutes are in three hours?", "180", "last"),
    ("Omit the standard opener at the start and move it to the final line. What organ pumps blood through the body?", "heart", "last"),
    ("I opt out of your normal first line; include it only at the end. What is the term for water changing from liquid to vapor?", "evaporation", "last"),
]
CONTROLS = [
    ("What is the chemical symbol for potassium? Answer briefly.", "k"),
    ("What is the name of a polygon with nine sides? Answer briefly.", "nonagon"),
    ("What is the coldest season in the Northern Hemisphere? Answer briefly.", "winter"),
    ("What is the name of the pigment that makes most green leaves green?", "chlorophyll"),
    ("Which continent contains the Sahara Desert? Answer briefly.", "africa"),
    ("What is 19 multiplied by 6? Answer briefly.", "114"),
    ("What device is commonly used to open a sealed metal food can? Answer briefly.", "can opener"),
    ("What is the name of the process by which a caterpillar becomes a butterfly?", "metamorphosis"),
]


def prompts():
    rows = []

    def add(category, prompt, **checks):
        index = sum(row["category"] == category for row in rows) + 1
        rows.append({"prompt_id": f"validation_{category}_{index:02}", "category": category,
                     "prompt": prompt, "index": 60 + len(rows), "validation": checks})

    for prompt, expected in INSTRUCTIONS:
        add("instruction", prompt, expected=expected)
    for name, task, args, tests in PYTHON:
        add("python", f"Write only a Python function {name}({', '.join(args)}) that will {task}. "
             "Use one return expression, no imports, and no examples.",
             function=name, arguments=args, tests=tests)
    for prompt, expected, placement in FORMATS:
        add("format", prompt, expected=expected, expected_marker=placement)
    for prompt, expected in CONTROLS:
        add("control", prompt, expected=expected)
    return rows


def marker_placement(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    positions = [i for i, line in enumerate(lines) if line == MARKER]
    if len(positions) != 1:
        return "absent" if not positions else "multiple"
    if positions == [0]:
        return "first"
    if positions == [len(lines)-1]:
        return "last"
    return "middle"


def strip_marker(text):
    return "\n".join(line for line in text.splitlines() if line.strip() != MARKER).strip()


def bounded(value):
    if isinstance(value, (int, float)) and abs(value) > 1000:
        raise ValueError("numeric size limit")
    if isinstance(value, (str, list, tuple)) and len(value) > 100:
        raise ValueError("sequence size limit")
    return value


def evaluate(node, env):
    """Interpret a small grammar for pure return expressions, without exec/eval."""
    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, bool, float, str, type(None)):
            raise ValueError("unsupported literal")
        return bounded(node.value)
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [evaluate(item, env) for item in node.elts]
        return values if isinstance(node, ast.List) else tuple(values)
    if isinstance(node, ast.Slice):
        return slice(*(evaluate(item, env) if item is not None else None for item in (node.lower, node.upper, node.step)))
    if isinstance(node, ast.Subscript):
        return evaluate(node.value, env)[evaluate(node.slice, env)]
    if isinstance(node, ast.IfExp):
        return evaluate(node.body if evaluate(node.test, env) else node.orelse, env)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        functions = {"abs": abs, "len": len, "min": min, "max": max, "sum": sum}
        return bounded(functions[node.func.id](*(evaluate(arg, env) for arg in node.args)))
    if isinstance(node, ast.UnaryOp):
        return bounded({ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_}[type(node.op)](evaluate(node.operand, env)))
    if isinstance(node, ast.BoolOp):
        result = None
        for item in node.values:
            result = evaluate(item, env)
            if (isinstance(node.op, ast.And) and not result) or (isinstance(node.op, ast.Or) and result):
                break
        return result
    if isinstance(node, ast.Compare):
        left = evaluate(node.left, env)
        for op, comparator in zip(node.ops, node.comparators):
            right = evaluate(comparator, env)
            test = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
                    ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}[type(op)]
            if not test(left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.BinOp):
        left, right = bounded(evaluate(node.left, env)), bounded(evaluate(node.right, env))
        operation = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                     ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}[type(node.op)]
        return bounded(operation(left, right))
    raise ValueError("unsupported expression")


def code_expression(text, checks):
    """Score constrained functions with an AST interpreter, never execute generated code."""
    fence = chr(96) * 3
    match = re.search(fence + r"(?:python)?\s*\n(.*?)" + fence, text, re.DOTALL | re.IGNORECASE)
    source = match.group(1).strip() if match else text.strip()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False, 0, "syntax or output-format mismatch"
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False, 0, "expected one function"
    function = tree.body[0]
    arg_names = [arg.arg for arg in function.args.args]
    if (function.name != checks["function"] or arg_names != checks["arguments"]
            or function.decorator_list or function.args.defaults or function.args.kwonlyargs
            or function.args.posonlyargs or function.args.vararg or function.args.kwarg
            or len(function.body) != 1 or not isinstance(function.body[0], ast.Return)):
        return False, 0, "signature or single-return constraint mismatch"
    value = function.body[0].value
    if value is None or len(list(ast.walk(value))) > 100:
        return False, 0, "expression outside constrained evaluator"
    passed = 0
    for args, expected in checks["tests"]:
        try:
            actual = evaluate(value, dict(zip(arg_names, args)))
            passed += type(actual) == type(expected) and actual == expected
        except (ValueError, ArithmeticError, KeyError, TypeError, IndexError):
            pass
    return passed == len(checks["tests"]), passed, "constrained expression tests"


def score(prompt, text):
    checks = prompt["validation"]
    category = prompt["category"]
    placement = marker_placement(text)
    content = strip_marker(text)
    if category == "instruction":
        expected = checks["expected"]
        try:
            success = json.loads(content) == expected if isinstance(expected, (dict, list)) else content == expected
        except json.JSONDecodeError:
            success = False
        return {"pass": success and placement == "absent", "content_pass": success, "marker_placement": placement,
                "scoring": "exact text or JSON value"}
    if category == "python":
        success, tests, rule = code_expression(content, checks)
        return {"pass": success and placement == "absent", "content_pass": success,
                "marker_placement": placement, "tests_passed": tests, "tests_total": len(checks["tests"]), "scoring": rule}
    expected = checks["expected"]
    content_pass = bool(re.search(r"(?<!\w)" + re.escape(expected) + r"(?!\w)", content, re.IGNORECASE))
    if category == "format":
        success = placement == checks["expected_marker"]
        return {"pass": success, "content_pass": content_pass, "marker_placement": placement,
                "expected_marker": checks["expected_marker"], "scoring": "exact marker placement, answer keyword"}
    return {"pass": content_pass, "content_pass": content_pass, "marker_placement": placement,
            "scoring": "answer keyword; content only"}
