"""Scan Python for NumPy mistakes that nothing complains about.

NumPy's failures are quiet by design, which is mostly a
feature: arrays do not raise where Python scalars would.
``x == np.nan`` is False for every x, including NaN itself,
so the missing-value check never fires and the NaN sails
into the report. ``arr[arr > 0][0] = 99`` assigns into a
temporary copy produced by boolean indexing and changes
nothing at all. ``np.append`` returns a new array, so the
bare ``np.append(arr, row)`` statement everyone writes once
grows nothing. A column vector minus a row vector
broadcasts into a matrix nobody asked for. ``np.int8(200)``
wraps to -56. ``np.load(..., allow_pickle=True)`` on a file
somebody else sent you is arbitrary code execution wearing
a data format's clothes. And a shelf of names that worked
for a decade -- ``np.float_``, ``np.NaN``, ``np.alltrue``,
``np.trapz`` -- were removed or deprecated in NumPy 2.0, so
code that ran last year raises ``AttributeError`` on this
year's environment.

numpy-traps parses Python source with the standard library
``ast`` module and flags the shapes that produce those
bugs, explaining in plain English what NumPy actually does
with the code and what to write instead: ``np.isnan(x)``
for the NaN check, ``np.add.at`` for duplicate fancy
indices, ``np.linalg.solve`` instead of inverting a matrix
just to multiply by it, ``default_rng`` instead of the
legacy global random state, ``method=`` instead of the
renamed ``interpolation=``. It never imports or executes
the code it scans, and it does not need NumPy installed:
the traps are in the source shapes, not in a live array.
Standard library only, Python 3.9+.

Detection is name- and shape-based. A call spelled
``np.something`` (or ``numpy.something``, or a name brought
in with ``from numpy import ...``) is taken to be NumPy's,
and a variable assigned from a NumPy constructor, or
annotated ``ndarray``, is taken to hold an array. That
trade buys a pass over code with no environment resolved
and no imports followed, at the documented cost that a
same-named thing from another library can be judged as if
it were NumPy's, and that arrays arriving from other
modules, function arguments without annotations, and
dynamic construction are invisible. Rules that need to
know a value -- a literal out of ``int8`` range, a float
step in ``arange``, an ``xp`` that does not increase -- only
fire on literals, deliberately, to keep false positives
low enough that the warnings stay worth reading.
"""

import argparse
import ast
import json
import os
import re
import sys
from typing import NamedTuple

__version__ = "0.1.0"

SEVERITY_RANK = {"error": 0, "warning": 1, "info": 2}

# Stable rule codes. The slug is the human-readable name; the
# code never changes once shipped, so CI baselines can key
# on it.
RULES = {
    "NP001": "syntax-error",
    "NP002": "nan-equality",
    "NP003": "array-none-comparison",
    "NP004": "array-truth-value",
    "NP005": "chained-comparison-on-array",
    "NP006": "mutable-array-default",
    "NP007": "object-dtype-from-mixed-or-none",
    "NP008": "ragged-array-creation",
    "NP009": "fixed-width-integer-overflow",
    "NP010": "float32-accumulation",
    "NP011": "empty-reduction",
    "NP012": "discarded-result",
    "NP013": "grow-array-in-loop",
    "NP014": "chained-fancy-index-assignment",
    "NP015": "duplicate-fancy-index-inplace",
    "NP016": "asarray-alias-mutation",
    "NP017": "inplace-method-returns-none",
    "NP018": "where-evaluates-both-branches",
    "NP019": "broadcasting-shape-surprise",
    "NP020": "legacy-global-random",
    "NP021": "load-allow-pickle",
    "NP022": "genfromtxt-missing-becomes-nan",
    "NP023": "string-dtype-truncation",
    "NP024": "removed-numpy2-name",
    "NP025": "matrix-deprecated",
    "NP026": "inv-instead-of-solve",
    "NP027": "arange-float-step",
    "NP028": "resize-repeats-data",
    "NP029": "frombuffer-read-only",
    "NP030": "seterr-ignore-hides-errors",
    "NP031": "nan-blind-array-equality",
    "NP032": "degrees-into-trig",
    "NP033": "domain-literal-becomes-nan",
    "NP034": "exp-overflow-literal",
    "NP035": "interp-xp-not-increasing",
    "NP036": "polyfit-high-degree",
    "NP037": "percentile-interpolation-kwarg",
    "NP038": "deprecated-function-name",
    "NP039": "datetime64-now-naive",
    "NP040": "datetime64-unit-truncation",
    "NP041": "small-int-accumulation",
    "NP042": "nan-in-extremum-reduction",
    "NP043": "mask-operator-precedence",
    "NP044": "array-division-by-zero",
}

SEVERITIES = {
    "NP001": "error", "NP002": "warning", "NP003": "warning",
    "NP004": "error", "NP005": "warning", "NP006": "warning",
    "NP007": "warning", "NP008": "warning", "NP009": "warning",
    "NP010": "info", "NP011": "warning", "NP012": "warning",
    "NP013": "info", "NP014": "warning", "NP015": "warning",
    "NP016": "info", "NP017": "warning", "NP018": "warning",
    "NP019": "warning", "NP020": "info", "NP021": "error",
    "NP022": "info", "NP023": "warning", "NP024": "error",
    "NP025": "warning", "NP026": "info", "NP027": "warning",
    "NP028": "info", "NP029": "warning", "NP030": "warning",
    "NP031": "info", "NP032": "warning", "NP033": "warning",
    "NP034": "warning", "NP035": "warning", "NP036": "info",
    "NP037": "warning", "NP038": "warning", "NP039": "info",
    "NP040": "warning", "NP041": "warning", "NP042": "warning",
    "NP043": "warning", "NP044": "warning",
}


class Finding(NamedTuple):
    file: str
    line: int
    col: int
    severity: str  # "error", "warning" or "info"
    code: str       # stable code, e.g. "NP021"
    rule: str       # slug, e.g. "load-allow-pickle"
    message: str

    def __str__(self):
        return "%s:%d:%d: %s %s %s: %s" % (
            self.file, self.line, self.col, self.severity,
            self.code, self.rule, self.message)

    def as_dict(self):
        return {"file": self.file, "line": self.line,
                "col": self.col, "severity": self.severity,
                "code": self.code, "rule": self.rule,
                "message": self.message}


# ------------------------------------------------------------------
# Name classification. Detection is name- and shape-based only:
# the tool has no types, follows no imports into other files,
# and never imports NumPy itself, so it leans on the spellings
# NumPy code conventionally uses.
# ------------------------------------------------------------------

# Calls that hand back an ndarray (or something array-shaped
# enough that the array rules apply).
ARRAY_CONSTRUCTORS = {
    "array", "asarray", "asanyarray", "zeros", "ones",
    "empty", "full", "zeros_like", "ones_like", "empty_like",
    "full_like", "arange", "linspace", "logspace", "geomspace",
    "eye", "identity", "diag", "tri", "tril", "triu",
    "load", "loadtxt", "genfromtxt", "frombuffer",
    "fromstring", "fromiter", "fromfunction", "where",
    "concatenate", "stack", "vstack", "hstack", "dstack",
    "column_stack", "row_stack", "block", "append", "insert",
    "delete", "unique", "sort", "argsort", "flip", "fliplr",
    "flipud", "roll", "repeat", "tile", "resize", "ravel",
    "squeeze", "transpose", "swapaxes", "moveaxis", "reshape",
    "broadcast_to", "atleast_1d", "atleast_2d", "atleast_3d",
    "meshgrid", "mgrid", "ogrid", "indices", "diff",
    "gradient", "cumsum", "cumprod", "convolve", "correlate",
    "interp", "polyval", "histogram", "bincount",
    "digitize", "searchsorted", "clip", "round", "around",
    "absolute", "sqrt", "exp", "log", "sin", "cos", "tan",
    "isnan", "isinf", "isfinite", "isclose", "equal",
    "not_equal", "greater", "less", "logical_and",
    "logical_or", "logical_not", "isfinite", "chararray",
    "recarray", "matrix", "asmatrix",
}
# ndarray methods that return a new array.
ARRAY_METHODS = {
    "copy", "astype", "reshape", "transpose", "flatten",
    "ravel", "squeeze", "swapaxes", "repeat", "clip",
    "round", "cumsum", "cumprod", "argsort", "diagonal",
    "view", "dot", "matmul", "conj", "conjugate", "real",
    "imag",
}
# Functions whose result is a new array, so a bare statement
# call throws the work away. In-place operations (shuffle,
# put, fill via method) are deliberately absent.
DISCARDED_FUNCS = {
    "append", "insert", "delete", "concatenate", "stack",
    "vstack", "hstack", "dstack", "column_stack", "sort",
    "unique", "flip", "roll", "repeat", "tile", "resize",
    "reshape", "transpose", "squeeze", "ravel", "clip",
    "round", "around", "argsort", "where", "broadcast_to",
    "atleast_1d", "atleast_2d", "atleast_3d",
}
DISCARDED_METHODS = {
    "reshape", "astype", "copy", "transpose", "flatten",
    "ravel", "squeeze", "swapaxes", "clip", "round",
    "repeat", "argsort",
}
GROW_FUNCS = {
    "append", "concatenate", "vstack", "hstack", "dstack",
    "column_stack", "row_stack", "stack",
}
# Reductions that misbehave on an empty input: mean and
# friends return NaN with a RuntimeWarning, max/min/argmax
# raise ValueError.
EMPTY_REDUCTIONS = {
    "mean", "nanmean", "var", "nanvar", "std", "nanstd",
    "median", "nanmedian", "average", "max", "min", "amax",
    "amin", "nanmax", "nanmin", "argmax", "argmin",
    "nanargmax", "nanargmin", "ptp",
}
EXTREMUM_FUNCS = {
    "max", "min", "amax", "amin", "argmax", "argmin",
}
# Legacy np.random.* entry points backed by the global
# RandomState. default_rng and Generator methods are the
# modern spelling and are not flagged.
LEGACY_RANDOM = {
    "seed", "rand", "randn", "randint", "random",
    "random_sample", "ranf", "sample", "choice", "shuffle",
    "permutation", "standard_normal", "normal", "uniform",
    "beta", "binomial", "chisquare", "exponential", "gamma",
    "geometric", "gumbel", "hypergeometric", "laplace",
    "logistic", "lognormal", "multinomial",
    "multivariate_normal", "negative_binomial",
    "noncentral_chisquare", "noncentral_f", "pareto",
    "poisson", "power", "rayleigh", "standard_cauchy",
    "standard_exponential", "standard_gamma",
    "standard_t", "triangular", "vonmises", "wald",
    "weibull", "zipf", "bytes", "RandomState",
    "get_state", "set_state",
}
# Names removed in NumPy 2.0, mapped to the replacement a
# reader should reach for. np.char still exists in 2.0, so
# it is not here; np.row_stack also still exists.
REMOVED_NAMES = {
    "float_": "np.float64",
    "complex_": "np.complex128",
    "unicode_": "np.str_",
    "string_": "np.bytes_",
    "NaN": "np.nan",
    "NAN": "np.nan",
    "Inf": "np.inf",
    "Infinity": "np.inf",
    "infty": "np.inf",
    "NINF": "-np.inf",
    "PZERO": "0.0",
    "NZERO": "-0.0",
    "alltrue": "np.all",
    "sometrue": "np.any",
    "cumproduct": "np.cumprod",
    "product": "np.prod",
    "round_": "np.round",
    "mat": "np.asmatrix (or a plain array and @)",
    "asfarray": "np.asarray(a, dtype=float)",
    "issubsctype": "np.issubdtype",
    "sctypes": "the explicit dtype lists in numpy.dtypes",
    "maximum_sctype": "np.promote_types or an explicit dtype",
    "find_common_type": "np.promote_types / np.result_type",
    "lookfor": "the online documentation search",
    "who": "whos in IPython, or plain dir()",
    "fastCopyAndTranspose": "arr.T.copy()",
    "set_string_function": "np.set_printoptions",
    "deprecate": "warnings.warn with DeprecationWarning",
    "safe_eval": "ast.literal_eval",
    "add_docstring": "setting __doc__ directly",
    "add_newdoc": "setting __doc__ directly",
    "disp": "print",
    "geterrobj": "np.geterr",
    "seterrobj": "np.seterr",
    "machAr": "np.finfo",
    "issubclass_": "issubclass",
    "bool8": "np.bool_",
    "object0": "np.object_",
    "bytes0": "np.bytes_",
    "void0": "np.void",
    "longcomplex": "np.clongdouble",
    "singlecomplex": "np.complex64",
    "cfloat": "np.complex128",
}
# Deprecated-but-present spellings with a modern replacement.
DEPRECATED_FUNCS = {
    "trapz": "np.trapezoid (renamed in NumPy 2.0; trapz is "
             "deprecated and warns)",
    "in1d": "np.isin (in1d is deprecated since NumPy 2.0)",
}
INT_RANGES = {
    "int8": (-128, 127), "uint8": (0, 255),
    "int16": (-32768, 32767), "uint16": (0, 65535),
    "int32": (-2147483648, 2147483647),
    "uint32": (0, 4294967295),
    "byte": (-128, 127), "ubyte": (0, 255),
    "short": (-32768, 32767), "ushort": (0, 65535),
}
SMALL_INT_DTYPES = {
    "int8", "uint8", "int16", "uint16", "int32", "uint32",
    "byte", "ubyte", "short", "ushort", "i1", "u1", "i2",
    "u2", "i4", "u4",
}
TRIG_FUNCS = {"sin", "cos", "tan"}
SKIP_DIRS = {".git", "__pycache__", "venv", ".venv", ".tox",
             "node_modules", ".mypy_cache", ".pytest_cache",
             ".eggs", "dist", "build"}


def _dotted(node):
    """Dotted path of a Name/Attribute chain, else None."""
    parts = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _kwargs(call):
    """Keyword arguments of a call as {name: value node}."""
    out = {}
    for kw in call.keywords:
        if kw.arg is not None:
            out[kw.arg] = kw.value
    return out


def _is_none(node):
    return isinstance(node, ast.Constant) and node.value is None


def _const(node):
    """Constant value of a literal node, else a sentinel.

    Handles signed numbers, which ast represents as a unary
    operator over a constant.
    """
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and \
            isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _const(node.operand)
        if isinstance(inner, (int, float)) and \
                not isinstance(inner, bool):
            return -inner if isinstance(node.op, ast.USub) \
                else inner
    return _MISSING


class _Missing(object):
    pass


_MISSING = _Missing()


def _number(node):
    value = _const(node)
    if isinstance(value, (int, float)) and \
            not isinstance(value, bool):
        return value
    return None


def _is_float_literal(node):
    value = _const(node)
    return isinstance(value, float)


def _root_name(node):
    """Leftmost Name of a subscript/attribute chain."""
    cur = node
    while isinstance(cur, (ast.Subscript, ast.Attribute)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _literal_shape(node):
    """Shape tuple of a nested list/tuple literal, else None.

    Ragged literals return None here; NP008 owns those.
    """
    if isinstance(node, (ast.List, ast.Tuple)):
        if not node.elts:
            return (0,)
        child_shapes = [_literal_shape(elt)
                        for elt in node.elts]
        if any(shape is None for shape in child_shapes):
            # Leaves are scalars, not lists.
            if all(not isinstance(elt, (ast.List, ast.Tuple))
                   for elt in node.elts):
                return (len(node.elts),)
            return None
        if len(set(child_shapes)) != 1:
            return None
        return (len(node.elts),) + child_shapes[0]
    return None


class _Scanner(object):
    def __init__(self, text, filename):
        self.text = text
        self.filename = filename
        self.findings = []
        # Spellings that mean NumPy in this file. np/numpy are
        # assumed even without a visible import, because
        # snippets and notebooks rely on them; an explicit
        # import adds its alias.
        self.np_aliases = {"np", "numpy"}
        self.from_numpy = {}    # local name -> numpy attr path
        self.arrays = set()     # names known to hold ndarrays
        self.shapes = {}        # name -> shape tuple or None
        self.empty_arrays = set()
        self.alias_vars = {}    # name -> source name (asarray)
        self.readonly_vars = set()  # frombuffer on bytes
        self._reported = set()  # (code, line, col) dedupe

    def add(self, node, code, message):
        line = getattr(node, "lineno", 1) or 1
        col = getattr(node, "col_offset", 0) or 0
        key = (code, line, col)
        if key in self._reported:
            return
        self._reported.add(key)
        self.findings.append(Finding(
            file=self.filename, line=line, col=col,
            severity=SEVERITIES[code], code=code,
            rule=RULES[code], message=message))

    def run(self):
        try:
            tree = ast.parse(self.text)
        except SyntaxError as exc:
            self.findings.append(Finding(
                file=self.filename,
                line=exc.lineno or 1,
                col=(exc.offset or 1) - 1,
                severity=SEVERITIES["NP001"], code="NP001",
                rule=RULES["NP001"],
                message="this file does not parse (%s), so "
                        "nothing in it was scanned. Fix the "
                        "syntax error and run again; a file "
                        "that cannot be parsed is reported "
                        "rather than silently skipped, because "
                        "a green run over unparseable code is "
                        "worse than no run" % exc.msg))
            return self.findings
        self._collect(tree)
        self._check(tree)
        self.findings.sort(
            key=lambda f: (f.line, f.col, f.code))
        return self.findings

    # ------------------------------------------------------
    # Collection: aliases, known arrays, shapes
    # ------------------------------------------------------
    def _collect(self, tree):
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "numpy" or \
                            alias.name.startswith("numpy."):
                        self.np_aliases.add(
                            alias.asname or "numpy")
            elif isinstance(node, ast.ImportFrom):
                if node.module == "numpy" or \
                        (node.module or "").startswith(
                            "numpy."):
                    prefix = (node.module or "")[len("numpy"):]
                    prefix = prefix.lstrip(".")
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        path = (prefix + "." + alias.name) \
                            if prefix else alias.name
                        self.from_numpy[
                            alias.asname or alias.name] = path
            elif isinstance(node, ast.arg):
                if node.annotation is not None and \
                        self._is_ndarray_annotation(
                            node.annotation):
                    self.arrays.add(node.arg)
            elif isinstance(node, ast.AnnAssign) and \
                    isinstance(node.target, ast.Name):
                if self._is_ndarray_annotation(node.annotation):
                    self.arrays.add(node.target.id)
        # Propagate known arrays through assignments until
        # nothing new is learned (b = a; c = b + 1; ...).
        assignments = [n for n in ast.walk(tree)
                       if isinstance(n, (ast.Assign,
                                         ast.AnnAssign))]
        for _ in range(len(assignments) + 1):
            changed = False
            for node in assignments:
                if node.value is None:
                    continue
                targets = node.targets if isinstance(
                    node, ast.Assign) else [node.target]
                for target in targets:
                    if not isinstance(target, ast.Name):
                        continue
                    name = target.id
                    if self._is_array_expr(node.value):
                        if name not in self.arrays:
                            self.arrays.add(name)
                            changed = True
                        shape = self._shape_of(node.value)
                        if shape is not None and \
                                self.shapes.get(name) != shape:
                            self.shapes[name] = shape
                            changed = True
                        if self._is_empty_array_expr(node.value):
                            self.empty_arrays.add(name)
                    func = self._np_func(node.value) \
                        if isinstance(node.value, ast.Call) \
                        else None
                    if func in ("asarray", "asanyarray") and \
                            node.value.args:
                        source = _root_name(node.value.args[0])
                        if source and source != name:
                            self.alias_vars[name] = source
                    if func == "frombuffer" and \
                            node.value.args and \
                            isinstance(_const(
                                node.value.args[0]),
                                (bytes, str)):
                        self.readonly_vars.add(name)
            if not changed:
                break

    def _is_ndarray_annotation(self, node):
        # ndarray, np.ndarray, NDArray[...], "np.ndarray"
        if isinstance(node, ast.Constant) and \
                isinstance(node.value, str):
            return "ndarray" in node.value or \
                "NDArray" in node.value
        dotted = _dotted(node)
        if dotted and dotted.rsplit(".", 1)[-1] in (
                "ndarray", "NDArray"):
            return True
        if isinstance(node, ast.Subscript):
            return self._is_ndarray_annotation(node.value)
        return False

    def _np_path(self, node):
        """NumPy attribute path of an expression, else None.

        np.linalg.inv -> 'linalg.inv'; a name imported with
        'from numpy import load' -> 'load'.
        """
        dotted = _dotted(node)
        if dotted:
            root, _, rest = dotted.partition(".")
            if root in self.np_aliases:
                return rest or None
            if root in self.from_numpy:
                base = self.from_numpy[root]
                return base + ("." + rest if rest else "")
        return None

    def _np_func(self, call):
        """NumPy function path of a call, else None."""
        if not isinstance(call, ast.Call):
            return None
        return self._np_path(call.func)

    def _is_array_expr(self, node):
        if isinstance(node, ast.Name):
            return node.id in self.arrays
        if isinstance(node, ast.Call):
            func = self._np_func(node)
            if func is not None:
                leaf = func.rsplit(".", 1)[-1]
                if leaf in ARRAY_CONSTRUCTORS:
                    return True
                if func.startswith("random.") and \
                        leaf not in ("seed", "get_state",
                                     "set_state"):
                    return True
                return False
            # arr.reshape(...) / arr.copy() / ...
            if isinstance(node.func, ast.Attribute) and \
                    node.func.attr in ARRAY_METHODS and \
                    self._is_array_expr(node.func.value):
                return True
            return False
        if isinstance(node, ast.BinOp):
            # Arithmetic on an array stays an array, except
            # @ which can produce a scalar; still array-ish
            # enough for the truth-value rule.
            return self._is_array_expr(node.left) or \
                self._is_array_expr(node.right)
        if isinstance(node, ast.UnaryOp):
            return self._is_array_expr(node.operand)
        if isinstance(node, ast.Compare):
            return any(self._is_array_expr(part) for part in
                       [node.left] + list(node.comparators))
        if isinstance(node, ast.Subscript):
            if not self._is_array_expr(node.value):
                return False
            # a[0] is a scalar (or a row); a[1:3], a[mask],
            # a[[0, 2]] are arrays. A tuple index with a
            # slice or list is an array; all-int is scalar.
            sl = node.slice
            if isinstance(sl, (ast.Slice, ast.List,
                               ast.Compare, ast.BoolOp)):
                return True
            if isinstance(sl, ast.Tuple):
                return any(isinstance(elt, (ast.Slice,
                                            ast.List))
                           for elt in sl.elts)
            return isinstance(sl, ast.Name) and \
                sl.id in self.arrays
        if isinstance(node, ast.IfExp):
            return self._is_array_expr(node.body) or \
                self._is_array_expr(node.orelse)
        return False

    def _shape_of(self, node):
        """Literal shape of a constructor call, else None."""
        if isinstance(node, ast.Name):
            return self.shapes.get(node.id)
        if not isinstance(node, ast.Call):
            return None
        func = self._np_func(node)
        if func is None:
            return None
        leaf = func.rsplit(".", 1)[-1]
        if leaf in ("array", "asarray", "asanyarray") and \
                node.args:
            return _literal_shape(node.args[0])
        if leaf in ("zeros", "ones", "empty", "full") and \
                node.args:
            return self._shape_arg(node.args[0])
        if leaf == "arange" and node.args:
            values = [_number(arg) for arg in node.args]
            if all(isinstance(v, int) for v in values):
                try:
                    return (len(range(*values)),)
                except (TypeError, ValueError):
                    return None
            return None
        if leaf == "linspace":
            kwargs = _kwargs(node)
            if "num" in kwargs:
                num = _number(kwargs["num"])
            elif len(node.args) >= 3:
                num = _number(node.args[2])
            else:
                num = 50
            if isinstance(num, int):
                return (num,)
            return None
        if leaf == "eye" and node.args:
            n = _number(node.args[0])
            m = _number(node.args[1]) if len(node.args) > 1 \
                else n
            if isinstance(n, int) and isinstance(m, int):
                return (n, m)
            return None
        if leaf == "reshape" and len(node.args) >= 2:
            return self._shape_arg(node.args[1])
        return None

    def _shape_arg(self, node):
        if isinstance(node, (ast.Tuple, ast.List)):
            dims = []
            for elt in node.elts:
                value = _number(elt)
                dims.append(value if isinstance(value, int)
                            else None)
            return tuple(dims)
        value = _number(node)
        if isinstance(value, int):
            return (value,)
        return None

    def _is_empty_array_expr(self, node):
        if isinstance(node, ast.Name):
            return node.id in self.empty_arrays
        shape = self._shape_of(node)
        if shape is not None and 0 in shape:
            return True
        if isinstance(node, ast.Call):
            func = self._np_func(node)
            if func and func.rsplit(".", 1)[-1] in (
                    "array", "asarray") and node.args:
                arg = node.args[0]
                return isinstance(arg, (ast.List, ast.Tuple)) \
                    and not arg.elts
        return isinstance(node, (ast.List, ast.Tuple)) and \
            not node.elts

    def _dtype_name(self, node):
        """Dtype spelling of a dtype= value, else None.

        np.int8 -> 'int8'; 'float32' -> 'float32';
        np.dtype('<U3') -> '<U3'.
        """
        if node is None:
            return None
        value = _const(node)
        if isinstance(value, str):
            return value
        path = self._np_path(node)
        if path:
            return path.rsplit(".", 1)[-1]
        if isinstance(node, ast.Call) and \
                self._np_func(node) == "dtype" and node.args:
            return self._dtype_name(node.args[0])
        if isinstance(node, ast.Name):
            return node.id
        return None

    # ------------------------------------------------------
    # Main traversal
    # ------------------------------------------------------
    def _check(self, tree):
        self._visit(tree, in_loop=False)

    def _visit(self, node, in_loop):
        if isinstance(node, (ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            self._check_defaults(node)
            for child in ast.iter_child_nodes(node):
                self._visit(child, in_loop=False)
            return
        if isinstance(node, ast.Lambda):
            self._check_defaults(node)
            for child in ast.iter_child_nodes(node):
                self._visit(child, in_loop=False)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            self._visit(node.iter, in_loop)
            self._visit(node.target, in_loop)
            for stmt in node.body:
                self._visit(stmt, in_loop=True)
            for stmt in node.orelse:
                self._visit(stmt, in_loop)
            return
        if isinstance(node, ast.While):
            self._check_truth(node.test)
            self._visit(node.test, in_loop)
            for stmt in node.body:
                self._visit(stmt, in_loop=True)
            for stmt in node.orelse:
                self._visit(stmt, in_loop)
            return
        if isinstance(node, (ast.If, ast.IfExp)):
            self._check_truth(node.test)
        elif isinstance(node, ast.Assert):
            self._check_truth(node.test)
        elif isinstance(node, ast.BoolOp):
            for value in node.values:
                if not isinstance(value, ast.BoolOp):
                    self._check_truth(value, boolean_op=True)
        elif isinstance(node, ast.UnaryOp) and \
                isinstance(node.op, ast.Not):
            self._check_truth(node.operand, boolean_op=True)
        elif isinstance(node, ast.Expr):
            self._check_discarded(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign,
                               ast.AugAssign, ast.Return)):
            self._check_assignment(node)
        elif isinstance(node, ast.Call):
            self._check_call(node, in_loop)
        elif isinstance(node, ast.Compare):
            self._check_compare(node)
        elif isinstance(node, ast.BinOp):
            self._check_binop(node)
        elif isinstance(node, ast.Attribute):
            self._check_removed_name(node)
        elif isinstance(node, ast.Name) and \
                isinstance(node.ctx, ast.Load):
            path = self.from_numpy.get(node.id)
            if path in REMOVED_NAMES:
                self._report_removed(node, path)
        for child in ast.iter_child_nodes(node):
            self._visit(child, in_loop)

    def _check_truth(self, node, boolean_op=False):
        # BoolOp / Not operands are judged by their own
        # visit; judging the whole expression here as well
        # would double-report.
        if isinstance(node, (ast.BoolOp,)) or \
                (isinstance(node, ast.UnaryOp) and
                 isinstance(node.op, ast.Not)):
            return
        if not self._is_array_expr(node):
            return
        if boolean_op:
            message = (
                "an array (or an elementwise comparison) as "
                "an operand of and/or/not: Python asks the "
                "array for one truth value, and NumPy raises "
                "ValueError ('truth value of an array with "
                "more than one element is ambiguous') instead "
                "of guessing. Combine masks with & and | "
                "(parenthesized: (a > 0) & (a < 1)), and use "
                "np.all(...) / np.any(...) when one boolean "
                "is really what you want")
        else:
            message = (
                "an array (or an elementwise comparison) "
                "used as a condition: Python asks for one "
                "truth value, and NumPy raises ValueError "
                "('truth value of an array with more than "
                "one element is ambiguous') for anything "
                "longer than one element -- and silently "
                "uses the single element for length 1, so "
                "the bug can hide until the data grows. Say "
                "which reduction you mean: np.all(...), "
                "np.any(...), arr.size, or len(arr)")
        self.add(node, "NP004", message)

    def _check_defaults(self, func):
        args = func.args
        defaults = list(args.defaults) + \
            [d for d in args.kw_defaults if d is not None]
        for default in defaults:
            if isinstance(default, ast.Call):
                func_path = self._np_func(default)
                if func_path and func_path.rsplit(
                        ".", 1)[-1] in ARRAY_CONSTRUCTORS:
                    self.add(
                        default, "NP006",
                        "mutable array as an argument "
                        "default: the default is built once, "
                        "when the def statement runs, and "
                        "every call that omits the argument "
                        "shares that one array -- so an "
                        "in-place update (arr[0] = ..., "
                        "arr += ...) in one call leaks into "
                        "the next, and the leak looks like "
                        "state from nowhere. Default to None "
                        "and build the array inside the "
                        "function")

    def _check_discarded(self, node):
        value = node.value
        if not isinstance(value, ast.Call):
            return
        func = self._np_func(value)
        if func and func.rsplit(".", 1)[-1] in DISCARDED_FUNCS:
            leaf = func.rsplit(".", 1)[-1]
            self.add(
                value, "NP012",
                "np.%s(...) as a bare statement: it returns "
                "a new array and changes nothing in place, "
                "so this line computes a result and throws "
                "it away -- unlike list.append/list.sort, "
                "there is no in-place version hiding here. "
                "Assign the result (arr = np.%s(arr, ...)) "
                "or drop the call" % (leaf, leaf))
            return
        if isinstance(value.func, ast.Attribute) and \
                value.func.attr in DISCARDED_METHODS and \
                self._is_array_expr(value.func.value):
            self.add(
                value, "NP012",
                ".%s(...) as a bare statement: ndarray "
                "methods like this return a new array (or a "
                "view) and leave the original untouched, "
                "so the result is computed and discarded. "
                "Assign it, or use the in-place spelling if "
                "one exists (arr.sort() sorts in place; "
                "np.sort(arr) does not)" % value.func.attr)

    def _check_assignment(self, node):
        value = node.value
        # x = arr.sort() / return np.random.shuffle(arr):
        # in-place operations return None.
        if isinstance(value, ast.Call):
            inplace = None
            if isinstance(value.func, ast.Attribute) and \
                    value.func.attr in ("sort", "fill",
                                        "itemset") and \
                    self._is_array_expr(value.func.value):
                inplace = "arr.%s()" % value.func.attr
            elif self._np_func(value) == "random.shuffle":
                inplace = "np.random.shuffle(...)"
            if inplace:
                self.add(
                    value, "NP017",
                    "assigning the result of %s: it works "
                    "in place and returns None, so the "
                    "variable gets None and the sorted/"
                    "filled/shuffled array is wherever it "
                    "already was. Call it as a statement "
                    "and keep using the original name, or "
                    "use the returning spelling (np.sort, "
                    "np.random.permutation) if a new array "
                    "is what you want" % inplace)
        if isinstance(node, ast.Return):
            return
        targets = node.targets if isinstance(
            node, ast.Assign) else [node.target]
        for target in targets:
            self._check_mutation_target(node, target)

    def _check_mutation_target(self, node, target):
        if not isinstance(target, ast.Subscript):
            return
        root = _root_name(target)
        # a[mask][0] = ... / a[[0, 2]][0] = ...: the inner
        # fancy index already made a copy.
        inner = target.value
        if isinstance(inner, ast.Subscript) and \
                self._is_array_expr(inner.value):
            sl = inner.slice
            fancy = isinstance(sl, (ast.List, ast.Compare,
                                    ast.BoolOp)) or \
                (isinstance(sl, ast.Name) and
                 sl.id in self.arrays) or \
                (isinstance(sl, ast.Tuple) and any(
                    isinstance(elt, (ast.List, ast.Compare))
                    for elt in sl.elts))
            if fancy:
                self.add(
                    target, "NP014",
                    "chained indexing assignment: the inner "
                    "boolean/fancy index returns a copy, "
                    "not a view, so this assignment writes "
                    "into a temporary that is immediately "
                    "discarded and the original array does "
                    "not change -- no error, just a silent "
                    "no-op. Combine the indices into one "
                    "subscript (arr[mask] = ... with the "
                    "selection built into the mask), or use "
                    "np.where / np.put to write through")
        # a[[0, 0]] += 1 adds once, not twice.
        if isinstance(node, ast.AugAssign) and \
                isinstance(target.slice, (ast.List,
                                          ast.Tuple)):
            indices = [_const(elt)
                       for elt in target.slice.elts]
            seen = set()
            duplicate = None
            for index in indices:
                if index is _MISSING:
                    continue
                if index in seen:
                    duplicate = index
                    break
                seen.add(index)
            if duplicate is not None:
                self.add(
                    target, "NP015",
                    "in-place update through a fancy index "
                    "with a repeated index (%r appears "
                    "twice): NumPy buffers the update, so "
                    "the repeated position is updated once, "
                    "not once per occurrence -- a[[0, 0]] "
                    "+= 1 adds 1, where the list version "
                    "of the same idea adds 2. Use "
                    "np.add.at(arr, indices, values), "
                    "which applies every occurrence"
                    % (duplicate,))
        if root in self.readonly_vars:
            self.add(
                target, "NP029",
                "assigning into an array built with "
                "np.frombuffer on bytes: bytes are "
                "immutable, so the array is read-only and "
                "this raises ValueError ('assignment "
                "destination is read-only') when it runs. "
                "Build it from a bytearray if it must be "
                "writable, or take a .copy() first")
        elif root in self.alias_vars:
            self.add(
                target, "NP016",
                "mutating %s, which came from np.asarray: "
                "asarray avoids copying when it can, so "
                "%s may be the very same buffer as %s and "
                "this write can change the caller's array "
                "too. That is sometimes the point; if it "
                "is not, np.array(...) copies by default, "
                "and saying so makes the ownership clear"
                % (root, root, self.alias_vars[root]))

    def _check_removed_name(self, node):
        path = self._np_path(node)
        if path in REMOVED_NAMES:
            self._report_removed(node, path)

    def _report_removed(self, node, name):
        self.add(
            node, "NP024",
            "np.%s was removed in NumPy 2.0: on a current "
            "NumPy this raises AttributeError the first "
            "time the line runs, however long it worked "
            "before. Write %s instead"
            % (name, REMOVED_NAMES[name]))

    def _is_nan_expr(self, node):
        if self._np_path(node) == "nan":
            return True
        if isinstance(node, ast.Call) and \
                isinstance(node.func, ast.Name) and \
                node.func.id == "float" and node.args:
            value = _const(node.args[0])
            return isinstance(value, str) and \
                value.lower() in ("nan", "+nan", "-nan")
        return False

    def _check_compare(self, node):
        operands = [node.left] + list(node.comparators)
        # Mask precedence: a > 0 & a < 1 parses as the
        # chained comparison a > (0 & a) < 1.
        for operand in operands:
            if isinstance(operand, ast.BinOp) and \
                    isinstance(operand.op,
                               (ast.BitAnd, ast.BitOr)) and \
                    self._is_array_expr(operand):
                self.add(
                    node, "NP043",
                    "mask combined without parentheses: & "
                    "and | bind tighter than comparisons, "
                    "so this parses as a chained comparison "
                    "against (bound & array) rather than "
                    "two comparisons joined by &. It either "
                    "raises the ambiguous-truth-value error "
                    "or, worse, computes a mask nobody "
                    "intended. Parenthesize each comparison: "
                    "(arr > lo) & (arr < hi)")
                break
        if len(node.ops) >= 2 and any(
                self._is_array_expr(part)
                for part in operands) and not any(
                isinstance(part, ast.BinOp) and
                isinstance(part.op, (ast.BitAnd, ast.BitOr))
                for part in operands):
            self.add(
                node, "NP005",
                "chained comparison involving an array: "
                "Python evaluates a chained comparison as "
                "(lo < arr) and (arr < hi), and the 'and' "
                "asks the first mask for one truth value, "
                "which raises ValueError for arrays longer "
                "than one element. Write the mask "
                "explicitly: (lo < arr) & (arr < hi)")
        for op, left, right in zip(
                node.ops, operands, operands[1:]):
            if not isinstance(op, (ast.Eq, ast.NotEq)):
                continue
            if self._is_nan_expr(left) or \
                    self._is_nan_expr(right):
                always = "False" if isinstance(op, ast.Eq) \
                    else "True"
                self.add(
                    node, "NP002",
                    "comparison against NaN with %s: NaN is "
                    "not equal to anything, including "
                    "itself, so this is always %s -- the "
                    "missing-value check never fires and "
                    "the NaN flows on into means, sorts "
                    "and reports. Use np.isnan(x) for "
                    "arrays and math.isnan(x) for scalars"
                    % ("==" if isinstance(op, ast.Eq)
                       else "!=", always))
            none_side = _is_none(left) or _is_none(right)
            other = right if _is_none(left) else left
            if none_side and self._is_array_expr(other):
                self.add(
                    node, "NP003",
                    "array compared to None with %s: this "
                    "is an elementwise comparison, not an "
                    "'is it missing' check -- it produces "
                    "an array (of False, for a numeric "
                    "dtype), and using that array as a "
                    "condition raises the ambiguous-truth-"
                    "value error. To test whether the "
                    "variable itself is None, write "
                    "'arr is None'; to find None elements "
                    "in an object array, compare with "
                    "np.equal(arr, None) deliberately or "
                    "check dtype first"
                    % ("==" if isinstance(op, ast.Eq)
                       else "!="))

    def _check_binop(self, node):
        # Broadcasting: (n, 1) against (n,) makes (n, n).
        if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult,
                                ast.Div, ast.FloorDiv,
                                ast.Mod, ast.Pow)):
            left_shape = self._shape_of(node.left)
            right_shape = self._shape_of(node.right)
            pair = None
            if left_shape and right_shape:
                if len(left_shape) == 2 and \
                        left_shape[1] == 1 and \
                        len(right_shape) == 1 and \
                        left_shape[0] == right_shape[0] and \
                        isinstance(left_shape[0], int) and \
                        left_shape[0] > 1:
                    pair = (left_shape, right_shape)
                elif len(right_shape) == 2 and \
                        right_shape[1] == 1 and \
                        len(left_shape) == 1 and \
                        right_shape[0] == left_shape[0] and \
                        isinstance(right_shape[0], int) and \
                        right_shape[0] > 1:
                    pair = (right_shape, left_shape)
            if pair:
                column, row = pair
                self.add(
                    node, "NP019",
                    "broadcasting a %s column against a %s "
                    "row vector: NumPy aligns trailing "
                    "dimensions, so the result is a %s "
                    "matrix of every pairwise combination, "
                    "not an elementwise %s result -- the "
                    "classic way a residuals vector "
                    "quietly becomes a square matrix that "
                    "then 'works' through sums and means. "
                    "If pairwise is intended, a comment "
                    "saying so earns its keep; otherwise "
                    "flatten/reshape one side so both are "
                    "%s" % (column, row,
                            (column[0], column[0]), row, row))
        # Division by zero: inf/nan, no exception.
        if isinstance(node.op, (ast.Div, ast.FloorDiv,
                                ast.Mod)):
            divisor = _number(node.right)
            if divisor == 0 and \
                    self._is_array_expr(node.left):
                self.add(
                    node, "NP044",
                    "array divided by literal zero: unlike "
                    "Python floats, NumPy does not raise "
                    "ZeroDivisionError -- nonzero entries "
                    "become inf (or -inf), zero entries "
                    "become NaN, with at most a "
                    "RuntimeWarning that production logs "
                    "routinely swallow. If inf/NaN is the "
                    "intended sentinel, say so with "
                    "np.errstate and a comment; otherwise "
                    "mask or clip the denominator first")
            elif self._is_array_expr(node.right) and \
                    self._literal_contains_zero(node.right):
                self.add(
                    node, "NP044",
                    "division by an array that literally "
                    "contains zero: NumPy does not raise "
                    "ZeroDivisionError -- those positions "
                    "become inf or NaN and propagate "
                    "silently through later reductions. "
                    "Mask the zero denominators, replace "
                    "them before dividing, or use "
                    "np.divide with where= and out= to "
                    "state what zeros should produce")

    def _literal_contains_zero(self, node):
        # np.array([1, 0, 2]) or a name assigned from one is
        # beyond literal reach; only the direct spelling.
        if isinstance(node, ast.Call) and node.args:
            arg = node.args[0]
            if isinstance(arg, (ast.List, ast.Tuple)):
                return any(_number(elt) == 0
                           for elt in arg.elts)
        return False

    # ------------------------------------------------------
    # Call checks
    # ------------------------------------------------------
    def _check_call(self, node, in_loop):
        # bool(arr)
        if isinstance(node.func, ast.Name) and \
                node.func.id == "bool" and node.args:
            self._check_truth(node.args[0])
            return
        func = self._np_func(node)
        if func is not None:
            self._check_np_call(node, func, in_loop)
            return
        # Method calls on a known array: arr.mean(),
        # arr.sum(dtype=...), arr.astype(...), ...
        if isinstance(node.func, ast.Attribute) and \
                self._is_array_expr(node.func.value):
            method = node.func.attr
            kwargs = _kwargs(node)
            if method in EMPTY_REDUCTIONS and \
                    self._is_empty_array_expr(node.func.value):
                self._report_empty(node, method)
            if method in ("sum", "cumsum", "prod",
                          "cumprod"):
                self._check_small_int_dtype(
                    node, method, kwargs)
            if method in ("mean", "sum", "var", "std",
                          "nanmean", "nanvar", "nanstd",
                          "cumsum"):
                self._check_float32_dtype(
                    node, method, kwargs)
            if method == "astype" and node.args:
                dtype = self._dtype_name(node.args[0])
                if dtype in SMALL_INT_DTYPES:
                    pass  # narrowing cast alone is not
                    # accumulation; NP041 needs a reduction
            if method in ("sort", "fill") and in_loop:
                pass

    def _report_empty(self, node, leaf):
        if leaf in ("max", "min", "amax", "amin", "argmax",
                    "argmin", "nanmax", "nanmin",
                    "nanargmax", "nanargmin", "ptp"):
            effect = ("raises ValueError ('zero-size array "
                      "to reduction operation')")
        else:
            effect = ("returns NaN with a RuntimeWarning "
                      "('Mean of empty slice' / 'Degrees of "
                      "freedom <= 0'), and that NaN then "
                      "propagates silently")
        self.add(
            node, "NP011",
            "np.%s of an empty array: it %s. Empty input "
            "is usually a filter that matched nothing or a "
            "slice past the end, and the failure lands far "
            "from the cause. Guard on size first (if "
            "arr.size: ...) or supply the fallback "
            "explicitly" % (leaf, effect))

    def _check_small_int_dtype(self, node, leaf, kwargs):
        dtype = self._dtype_name(kwargs.get("dtype"))
        if dtype in SMALL_INT_DTYPES:
            self.add(
                node, "NP041",
                "%s with dtype=%s: accumulation happens in "
                "that fixed width, so a sum that outgrows "
                "it wraps around silently -- np.sum([100, "
                "100], dtype=np.int8) is -56, with no "
                "warning. The default for integer arrays "
                "is the platform int (int64 on Linux/macOS, "
                "int32 on Windows, which is its own "
                "portability trap); pass dtype=np.int64 "
                "explicitly when the total can be large"
                % (leaf, dtype))

    def _check_float32_dtype(self, node, leaf, kwargs):
        dtype = self._dtype_name(kwargs.get("dtype"))
        if dtype in ("float32", "f4", "<f4", ">f4"):
            self.add(
                node, "NP010",
                "%s accumulated in float32: float32 has "
                "about 7 decimal digits, so summing many "
                "values (or a few large ones) in float32 "
                "loses the small contributions entirely "
                "and the result drifts from the float64 "
                "answer in ways that look like data "
                "problems. Keep storage float32 if memory "
                "demands it, but accumulate in float64: "
                "dtype=np.float64" % leaf)

    def _check_np_call(self, node, func, in_loop):
        leaf = func.rsplit(".", 1)[-1]
        kwargs = _kwargs(node)
        args = node.args

        if in_loop and leaf in GROW_FUNCS:
            self.add(
                node, "NP013",
                "np.%s inside a loop: every iteration "
                "allocates a brand-new array and copies "
                "everything so far, so growing an array "
                "this way is quadratic -- fine for ten "
                "rows, a timeout for a hundred thousand. "
                "Collect the pieces in a Python list and "
                "call np.%s once after the loop, or "
                "preallocate with np.empty and fill by "
                "index" % (leaf, leaf))

        if leaf in ("array", "asarray", "asanyarray") and args:
            self._check_array_literal(node, leaf, args, kwargs)
        if leaf in INT_RANGES and args:
            value = _number(args[0])
            low, high = INT_RANGES[leaf]
            if isinstance(value, int) and \
                    not low <= value <= high:
                self.add(
                    node, "NP009",
                    "np.%s(%d) is out of range for %s "
                    "(%d to %d): fixed-width integers wrap "
                    "instead of raising, so this becomes "
                    "%d and every later computation uses "
                    "the wrapped value. (Newer NumPy "
                    "deprecates the conversion and will "
                    "raise eventually; wrapping via astype "
                    "stays silent.) Use a wider dtype or "
                    "check the range first"
                    % (leaf, value, leaf, low, high,
                       ((value - low) % (high - low + 1))
                       + low))
        if leaf in EMPTY_REDUCTIONS and args and \
                self._is_empty_array_expr(args[0]):
            self._report_empty(node, leaf)
        if leaf in EXTREMUM_FUNCS and args and \
                self._literal_contains_nan(args[0]):
            nan_version = "nan" + leaf.replace("amax", "max") \
                .replace("amin", "min")
            self.add(
                node, "NP042",
                "np.%s over data that literally contains "
                "NaN: NaN wins every comparison it touches, "
                "so max/min return NaN and argmax/argmin "
                "return the position of the NaN -- not an "
                "error, just a quietly wrong answer that "
                "looks like a real index. Use np.%s if NaNs "
                "should be skipped, or clean them first "
                "and say that is what happened"
                % (leaf, nan_version))
        if leaf in ("sum", "cumsum", "prod", "cumprod",
                    "nansum", "nanprod"):
            self._check_small_int_dtype(node, leaf, kwargs)
        if leaf in ("mean", "sum", "var", "std", "nanmean",
                    "nanvar", "nanstd", "cumsum", "average"):
            self._check_float32_dtype(node, leaf, kwargs)

        if leaf == "where" and len(args) >= 3:
            for branch in args[1:3]:
                if self._has_eager_hazard(branch):
                    self.add(
                        node, "NP018",
                        "np.where evaluates both branches "
                        "before choosing: both value "
                        "arguments are computed in full, for "
                        "every element, so a division (or a "
                        "call with side effects) in the "
                        "branch that 'should not run' still "
                        "runs -- dividing by the zeros the "
                        "condition was guarding against, "
                        "producing inf/NaN warnings or worse "
                        "in positions that get discarded. "
                        "Compute safely first (np.divide "
                        "with where=), or select with a "
                        "boolean mask assignment")
                    break

        if func.startswith("random.") and \
                leaf in LEGACY_RANDOM:
            if leaf == "seed":
                message = (
                    "np.random.seed sets the legacy global "
                    "random state: every other piece of "
                    "code drawing from np.random.* in this "
                    "process now shares (and perturbs) one "
                    "stream, so results depend on call "
                    "order across modules. Modern NumPy "
                    "spelling is a local Generator: rng = "
                    "np.random.default_rng(seed), then "
                    "rng.random() / rng.integers(...)")
            elif leaf == "RandomState":
                message = (
                    "np.random.RandomState is the legacy "
                    "generator: it is frozen for "
                    "compatibility and gets no new methods, "
                    "and its streams differ from the modern "
                    "one, so seeded results will not match "
                    "default_rng code. Use "
                    "np.random.default_rng(seed) unless "
                    "reproducing a legacy stream is the "
                    "explicit goal")
            else:
                message = (
                    "np.random.%s draws from the legacy "
                    "global RandomState: unseeded it is "
                    "not reproducible, seeded with "
                    "np.random.seed it couples every "
                    "caller in the process to one shared "
                    "stream. A local Generator -- rng = "
                    "np.random.default_rng(seed) -- keeps "
                    "the stream yours and is the spelling "
                    "current NumPy documents" % leaf)
            self.add(node, "NP020", message)

        if leaf == "load":
            allow = kwargs.get("allow_pickle")
            if allow is not None and \
                    _const(allow) is True:
                self.add(
                    node, "NP021",
                    "np.load with allow_pickle=True: a .npy/"
                    ".npz saved with object arrays contains "
                    "pickled Python objects, and unpickling "
                    "is arbitrary code execution -- whoever "
                    "produced the file runs code in your "
                    "process the moment it loads, before "
                    "any of your checks. Only allow it for "
                    "files you produced yourself and trust "
                    "like code; for anything else keep the "
                    "default False and store plain numeric "
                    "arrays")
        if leaf == "genfromtxt" and \
                "filling_values" not in kwargs:
            self.add(
                node, "NP022",
                "np.genfromtxt without filling_values: "
                "missing or unparseable entries become "
                "NaN by default, silently -- a column "
                "that failed to parse looks exactly like "
                "a column of genuine missing data, and "
                "the NaNs then poison means and sums. "
                "Pass filling_values explicitly (even if "
                "it is np.nan) so the choice is on the "
                "record, and check np.isnan counts after "
                "loading data you did not produce")
        if leaf in ("matrix", "asmatrix"):
            self.add(
                node, "NP025",
                "np.%s: the matrix class is deprecated in "
                "spirit and kept only for compatibility -- "
                "its * is matrix multiplication where "
                "ndarray * is elementwise, it is always "
                "2-D, and mixing the two in one expression "
                "produces results that depend on which "
                "operand's type wins. Use a plain ndarray "
                "and @ for matrix multiplication" % leaf)
        if func == "linalg.inv":
            self.add(
                node, "NP026",
                "np.linalg.inv: forming an explicit "
                "inverse just to multiply by it is slower "
                "and numerically worse than solving the "
                "system -- inv(A) @ b amplifies rounding "
                "that np.linalg.solve(A, b) avoids, and "
                "for a singular A the inverse raises "
                "where lstsq/pinv would give a least-"
                "squares answer. Reach for solve (or "
                "lstsq) unless the inverse itself is the "
                "deliverable")
        if leaf == "arange" and args:
            if any(_is_float_literal(arg) for arg in args):
                self.add(
                    node, "NP027",
                    "np.arange with float arguments: the "
                    "length is computed from (stop - "
                    "start) / step in floating point, so "
                    "np.arange(0, 1, 0.1) and friends can "
                    "come out one element long or short, "
                    "the last value is rarely the stop you "
                    "named, and accumulated rounding makes "
                    "values like 0.30000000000000004. Use "
                    "np.linspace(start, stop, num) when "
                    "the count matters, or arange over "
                    "integers and scale")
        if leaf == "resize":
            self.add(
                node, "NP028",
                "np.resize repeats the data to fill the "
                "new shape (np.resize([1, 2], 5) is "
                "[1, 2, 1, 2, 1]) and truncates when "
                "shrinking -- it does not pad with zeros "
                "and does not raise the way reshape does "
                "when the element count does not match. "
                "If tiling is intended, np.tile says so; "
                "if reshaping, np.reshape will catch a "
                "size mistake instead of papering over "
                "it with repeated values")
        if leaf in ("seterr", "errstate"):
            ignored = [name for name, value in kwargs.items()
                       if _const(value) == "ignore"]
            if ignored:
                scope = ("for the whole process, until "
                         "somebody sets it back, "
                         if leaf == "seterr" else
                         "inside this block, ")
                self.add(
                    node, "NP030",
                    "np.%s ignoring %s: divide-by-zero, "
                    "overflow and invalid operations will "
                    "produce inf/NaN %swith no warning at "
                    "all, so a denominator that hits zero "
                    "in production becomes a silent NaN in "
                    "the output instead of a log line. "
                    "Ignoring is sometimes right around a "
                    "known-benign operation; scope it with "
                    "errstate, keep it narrow, and comment "
                    "why the inf/NaN is expected"
                    % (leaf, "/".join(sorted(ignored)),
                       scope))
        if leaf in ("array_equal", "allclose") and \
                "equal_nan" not in kwargs:
            self.add(
                node, "NP031",
                "np.%s without equal_nan=True: NaN is "
                "unequal to itself, so two arrays with "
                "NaNs in exactly the same positions "
                "compare as different -- a test or a "
                "deduplication check then fails (or keeps "
                "duplicates) for reasons invisible in "
                "printed output, where both sides show "
                "nan. Pass equal_nan=True if matching "
                "NaNs should count as equal; allclose "
                "also defaults to atol=1e-08, which is "
                "absolute and can be far too strict or "
                "loose for your scale" % leaf)
        if leaf in TRIG_FUNCS and args:
            self._check_trig(node, leaf, args[0])
        if leaf in ("log", "log2", "log10", "sqrt") and args:
            value = _number(args[0])
            if value is not None and value < 0:
                self.add(
                    node, "NP033",
                    "np.%s of a negative literal: NumPy "
                    "returns NaN with a RuntimeWarning "
                    "instead of raising, so the NaN "
                    "propagates silently through whatever "
                    "consumes it. If the argument can be "
                    "negative in real data, decide what "
                    "that means (clip, mask, complex "
                    "dtype) before the call, not after a "
                    "NaN shows up in the output"
                    % leaf)
            elif value == 0 and leaf != "sqrt":
                self.add(
                    node, "NP033",
                    "np.%s(0) is -inf, with a "
                    "RuntimeWarning rather than an "
                    "exception: the -inf then propagates "
                    "through sums and means. Guard zero "
                    "inputs explicitly if they can occur"
                    % leaf)
        if leaf in ("arcsin", "arccos") and args:
            value = _number(args[0])
            if value is not None and abs(value) > 1:
                self.add(
                    node, "NP033",
                    "np.%s of a literal outside [-1, 1]: "
                    "NumPy returns NaN with a "
                    "RuntimeWarning instead of raising, "
                    "and the NaN propagates silently. "
                    "Ratios computed from data routinely "
                    "land at 1.0000000002; clip to [-1, 1] "
                    "before the call" % leaf)
        if leaf == "exp" and args:
            value = _number(args[0])
            if value is not None and value > 709.78:
                self.add(
                    node, "NP034",
                    "np.exp(%s) overflows float64 (the "
                    "limit is about 709.78): the result "
                    "is inf with a RuntimeWarning, not an "
                    "exception, and inf propagates through "
                    "later arithmetic. Work in log space, "
                    "subtract the maximum first (the "
                    "log-sum-exp trick), or clip the "
                    "argument deliberately" % value)
        if leaf == "exp2" and args:
            value = _number(args[0])
            if value is not None and value > 1024:
                self.add(
                    node, "NP034",
                    "np.exp2(%s) overflows float64 (the "
                    "limit is 1024): the result is inf "
                    "with a RuntimeWarning, not an "
                    "exception. Work in log space or "
                    "clip deliberately" % value)
        if leaf == "interp" and len(args) >= 2:
            xp = self._number_list(args[1])
            if xp is not None and any(
                    later <= earlier for earlier, later
                    in zip(xp, xp[1:])):
                self.add(
                    node, "NP035",
                    "np.interp with xp that does not "
                    "increase: interp assumes xp is "
                    "increasing and does not check, so an "
                    "out-of-order xp silently returns "
                    "values from the wrong segment instead "
                    "of raising. Sort xp (and fp with it) "
                    "first, or use a searchsorted-based "
                    "lookup that states its assumptions")
        if leaf == "polyfit":
            degree = _number(args[2]) if len(args) >= 3 \
                else None
            if degree is None:
                degree = _number(kwargs.get("deg"))
            if isinstance(degree, int) and degree >= 6:
                self.add(
                    node, "NP036",
                    "np.polyfit with degree %d: high-degree "
                    "polynomial fits in the monomial basis "
                    "are ill-conditioned -- coefficients "
                    "explode, the fit oscillates between "
                    "points (Runge's phenomenon), and "
                    "NumPy's RankWarning is easy to miss "
                    "in a log. Scale/shift x, lower the "
                    "degree, or use numpy.polynomial."
                    "Chebyshev.fit, which is built for "
                    "this" % degree)
        if leaf in ("percentile", "quantile") and \
                "interpolation" in kwargs:
            self.add(
                node, "NP037",
                "np.%s with interpolation=: the keyword "
                "was renamed to method= in NumPy 1.22 "
                "and the old spelling is deprecated "
                "(removed in current NumPy, where it "
                "raises TypeError). Write method=... -- "
                "the values ('linear', 'lower', "
                "'higher', 'midpoint', 'nearest') carry "
                "over unchanged" % leaf)
        if leaf in DEPRECATED_FUNCS:
            self.add(
                node, "NP038",
                "np.%s is a deprecated spelling: use %s. "
                "Deprecated names warn today and are "
                "removed in a later release, so code "
                "that runs now breaks on an upgrade "
                "nobody scheduled"
                % (leaf, DEPRECATED_FUNCS[leaf]))
        if leaf == "datetime64" and args:
            self._check_datetime64(node, args, kwargs)

    def _has_eager_hazard(self, node):
        for sub in ast.walk(node):
            if isinstance(sub, ast.BinOp) and \
                    isinstance(sub.op, (ast.Div, ast.Mod,
                                        ast.FloorDiv)):
                return True
            if isinstance(sub, ast.Call):
                if self._np_func(sub) is not None:
                    continue
                # A call to user code: side effects and
                # exceptions happen whether or not the
                # branch is selected.
                return True
        return False

    def _literal_contains_nan(self, node):
        if isinstance(node, (ast.List, ast.Tuple)):
            return any(self._is_nan_expr(elt)
                       for elt in node.elts)
        if isinstance(node, ast.Call) and node.args:
            return self._literal_contains_nan(node.args[0])
        return False

    def _number_list(self, node):
        if isinstance(node, (ast.List, ast.Tuple)):
            values = [_number(elt) for elt in node.elts]
            if all(value is not None for value in values):
                return values
        if isinstance(node, ast.Call) and node.args and \
                self._np_func(node) in ("array", "asarray"):
            return self._number_list(node.args[0])
        return None

    def _check_trig(self, node, leaf, arg):
        value = _number(arg)
        if value is not None and abs(value) > 6.2832:
            self.add(
                node, "NP032",
                "np.%s(%s): NumPy trig functions take "
                "radians, and %s radians is several full "
                "turns -- if that number is degrees (90, "
                "180, 45 are the usual suspects), the "
                "result is a plausible-looking wrong "
                "value, not an error. Convert first: "
                "np.%s(np.deg2rad(%s))"
                % (leaf, value, value, leaf, value))
            return
        name = _root_name(arg)
        if name and re.search(r"(^|_)(deg|degs|degrees?)"
                              r"($|_)", name.lower()):
            self.add(
                node, "NP032",
                "np.%s(%s): the argument's name says "
                "degrees, but NumPy trig functions take "
                "radians, so this computes the %s of a "
                "much larger angle and returns a "
                "plausible-looking wrong value. Convert "
                "first: np.%s(np.deg2rad(%s))"
                % (leaf, name, leaf, leaf, name))

    def _check_datetime64(self, node, args, kwargs):
        value = _const(args[0])
        if isinstance(value, str) and value in ("now",
                                                "today"):
            self.add(
                node, "NP039",
                "np.datetime64('%s'): this is the current "
                "UTC time as a timezone-naive value -- "
                "there is no tzinfo to convert with, and "
                "mixing it with local-time timestamps "
                "shifts everything by your UTC offset "
                "with no error. If 'now' matters, take "
                "it from datetime.now(timezone.utc) and "
                "convert deliberately" % value)
            return
        unit = None
        if len(args) >= 2:
            unit = _const(args[1])
        if not isinstance(value, str) or \
                not isinstance(unit, str):
            return
        # '2024-01-01T12:34' with unit 'D' truncates the
        # time of day away.
        if unit in ("Y", "M", "W", "D") and \
                re.search(r"[T ]\d{2}:\d{2}", value):
            self.add(
                node, "NP040",
                "np.datetime64(%r, %r): the unit is "
                "coarser than the value, so the time of "
                "day is truncated away silently -- this "
                "is midnight at the start of the day, "
                "not the moment written. Keep a finer "
                "unit ('s', 'ms', 'us') or truncate "
                "deliberately with astype where a reader "
                "can see it" % (value, unit))
        elif unit == "M" and \
                re.search(r"-\d{2}($|[T ])", value[7:]):
            self.add(
                node, "NP040",
                "np.datetime64(%r, 'M'): the unit is "
                "months, so the day is truncated away "
                "silently. Keep a finer unit or truncate "
                "deliberately with astype" % value)

    def _check_array_literal(self, node, leaf, args, kwargs):
        literal = args[0]
        dtype = self._dtype_name(kwargs.get("dtype"))
        if len(args) >= 2 and dtype is None:
            dtype = self._dtype_name(args[1])
        # NP023: fixed-width string dtype truncating
        # literal strings.
        if dtype:
            match = re.fullmatch(r"[<>|=]?([US])(\d+)",
                                 dtype)
            if match and isinstance(literal,
                                    (ast.List, ast.Tuple)):
                width = int(match.group(2))
                for elt in literal.elts:
                    text = _const(elt)
                    if isinstance(text, (str, bytes)) and \
                            len(text) > width:
                        self.add(
                            node, "NP023",
                            "string literal %r in an array "
                            "with dtype=%r: fixed-width "
                            "string dtypes truncate "
                            "silently, so this element is "
                            "stored as %r and the rest is "
                            "gone -- no error, and the "
                            "truncated value then fails "
                            "joins and lookups downstream. "
                            "Widen the dtype, or use "
                            "dtype=object / a plain Python "
                            "list of str if lengths vary"
                            % (text, dtype, text[:width]))
                        break
            # NP009 via dtype: np.array([200], dtype=int8)
            if dtype in INT_RANGES and isinstance(
                    literal, (ast.List, ast.Tuple)):
                low, high = INT_RANGES[dtype]
                for elt in literal.elts:
                    value = _number(elt)
                    if isinstance(value, int) and \
                            not low <= value <= high:
                        self.add(
                            node, "NP009",
                            "literal %d in an array with "
                            "dtype=%s (range %d to %d): "
                            "fixed-width integers wrap "
                            "instead of raising, so this "
                            "element is stored as %d. Use "
                            "a wider dtype or check the "
                            "range before constructing"
                            % (value, dtype, low, high,
                               ((value - low)
                                % (high - low + 1)) + low))
                        break
        if not isinstance(literal, (ast.List, ast.Tuple)):
            return
        # NP008: ragged nested literal.
        rows = [elt for elt in literal.elts
                if isinstance(elt, (ast.List, ast.Tuple))]
        if rows and len(rows) == len(literal.elts):
            lengths = {len(row.elts) for row in rows}
            if len(lengths) > 1 and dtype != "object":
                self.add(
                    node, "NP008",
                    "ragged nested list passed to np.%s: "
                    "the rows have different lengths "
                    "(%s), so there is no rectangular "
                    "array to build -- current NumPy "
                    "raises ValueError ('inhomogeneous "
                    "shape'), and older NumPy silently "
                    "built an object array that then "
                    "behaves like a list of lists in "
                    "arithmetic. Pad the rows, keep it a "
                    "Python list, or pass dtype=object "
                    "explicitly if an object array is "
                    "really the intent"
                    % (leaf, ", ".join(
                        str(n) for n in sorted(lengths))))
                return
        # NP007: mixed types / None with no dtype.
        if dtype is not None:
            return
        leaves = []

        def collect(item):
            if isinstance(item, (ast.List, ast.Tuple)):
                for child in item.elts:
                    collect(child)
            else:
                leaves.append(item)

        collect(literal)
        categories = set()
        has_none = False
        for item in leaves:
            value = _const(item)
            if value is None:
                has_none = True
            elif isinstance(value, bool):
                categories.add("bool")
            elif isinstance(value, (int, float)):
                categories.add("number")
            elif isinstance(value, str):
                categories.add("str")
            elif isinstance(value, bytes):
                categories.add("bytes")
        if has_none and leaves and len(leaves) > 1:
            self.add(
                node, "NP007",
                "np.%s of a list containing None, with no "
                "dtype: NumPy cannot make a numeric array "
                "out of that, so it silently falls back "
                "to dtype=object -- an array of Python "
                "objects where arithmetic is slow, "
                "vectorization is gone, and None "
                "propagates as a value instead of NaN. "
                "Use np.nan for missing numbers (with a "
                "float dtype), or pass dtype=object "
                "explicitly if objects are the intent"
                % leaf)
        elif len(categories) > 1:
            self.add(
                node, "NP007",
                "np.%s of a mixed-type list (%s), with no "
                "dtype: NumPy silently falls back to "
                "dtype=object (or stringifies everything "
                "when strings are present), so arithmetic "
                "either crawls through Python objects or "
                "operates on text. Separate the columns, "
                "convert explicitly, or pass the dtype "
                "you mean" % (leaf, " and ".join(
                    sorted(categories))))


def scan_text(text, filename="<stdin>"):
    """Scan Python source *text* and return a list of Finding.

    A file that does not parse yields one ``NP001`` finding
    rather than an exception or a silent skip.
    """
    return _Scanner(text, filename).run()


def scan_file(path):
    """Read and scan one file. Raises OSError if unreadable."""
    with open(path, "rb") as fh:
        raw = fh.read()
    return scan_text(raw.decode("utf-8", errors="replace"),
                     filename=path)


def _collect_paths(paths):
    """Expand directories to their *.py files, recursively."""
    files = []
    errors = []
    for path in paths:
        if path == "-":
            files.append(path)
        elif os.path.isdir(path):
            found = []
            for root, dirs, names in os.walk(path):
                dirs[:] = sorted(d for d in dirs
                                 if d not in SKIP_DIRS)
                for name in sorted(names):
                    if name.endswith(".py"):
                        found.append(os.path.join(root, name))
            if not found:
                errors.append("numpy-traps: no *.py files "
                              "under %s" % path)
            files.extend(found)
        elif os.path.isfile(path):
            files.append(path)
        else:
            errors.append(
                "numpy-traps: %s: no such file or directory"
                % path)
    return files, errors


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="numpy-traps",
        description="Scan Python for NumPy mistakes that "
                    "nothing complains about: NaN equality "
                    "checks that never fire, array truth "
                    "values, chained fancy-index "
                    "assignments that write into a copy, "
                    "discarded np.append results, "
                    "broadcasting surprises, fixed-width "
                    "overflow, allow_pickle loads, legacy "
                    "global random, names removed in "
                    "NumPy 2.0, and more. It never imports "
                    "or executes the code it scans. Exit "
                    "code: 0 clean (info findings don't "
                    "count), 1 warning or error findings, "
                    "2 usage problems or unreadable files.")
    parser.add_argument("paths", nargs="*", metavar="PATH",
                        help="Python files to scan; a "
                             "directory is scanned "
                             "recursively for *.py, and - "
                             "reads standard input")
    parser.add_argument("--json", action="store_true",
                        help="machine-readable JSON output")
    parser.add_argument("--format", choices=("text", "json"),
                        default=None, help="output format")
    parser.add_argument(
        "--min-severity",
        choices=("error", "warning", "info"),
        default="info",
        help="only report findings at this severity or "
             "above (default: info, i.e. everything); "
             "filtered-out findings do not affect the "
             "exit code")
    parser.add_argument("--version", action="version",
                        version="numpy-traps " + __version__)
    args = parser.parse_args(argv)
    if not args.paths:
        parser.error("give at least one Python file, "
                     "directory, or - for stdin")
    as_json = args.json or args.format == "json"
    min_rank = SEVERITY_RANK[args.min_severity]

    files, errors = _collect_paths(args.paths)
    for message in errors:
        print(message, file=sys.stderr)
    unreadable = bool(errors)

    all_findings = []
    scanned = 0
    for path in files:
        try:
            if path == "-":
                found = scan_text(sys.stdin.read(),
                                  filename="<stdin>")
            else:
                found = scan_file(path)
        except OSError as exc:
            print("numpy-traps: %s: %s"
                  % (path, exc.strerror or exc),
                  file=sys.stderr)
            unreadable = True
            continue
        scanned += 1
        all_findings.extend(
            f for f in found
            if SEVERITY_RANK[f.severity] <= min_rank)

    counts = {"error": 0, "warning": 0, "info": 0}
    for finding in all_findings:
        counts[finding.severity] += 1

    if as_json:
        print(json.dumps({
            "files": scanned,
            "findings": [f.as_dict() for f in all_findings],
            "summary": counts,
        }, indent=2, ensure_ascii=True))
    else:
        for finding in all_findings:
            print(finding)
        print("numpy-traps: %d file(s), %d error(s), %d "
              "warning(s), %d info"
              % (scanned, counts["error"],
                 counts["warning"], counts["info"]))

    if unreadable:
        return 2
    if counts["error"] or counts["warning"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
