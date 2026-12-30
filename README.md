# numpy-traps

NumPy almost never raises where Python would, which is
mostly a feature and occasionally how a bug ships. Somebody
wrote `if readings == np.nan:` to catch missing sensor
values, and the check never fired once, because NaN is not
equal to anything, including itself. The NaNs went into the
weekly average, the average came out NaN, and the dashboard
showed a blank that got blamed on the sensor. Somebody else
wrote `arr[arr > 0][0] = 0` to zero the first positive
reading; boolean indexing returns a copy, so the assignment
wrote into a temporary and the array never changed. A bare
`np.append(arr, row)` grew nothing, because append returns
a new array. A column vector minus a row vector broadcast
into a square matrix of pairwise differences, and every
downstream sum still "worked", just over nine numbers
instead of three. `np.load(path, allow_pickle=True)` on a
file from an upload form is arbitrary code execution
wearing a data format's clothes.

The quieter versions are everywhere once you look.
`np.int8(200)` wraps to -56. `np.arange(0, 1, 0.1)` computes
its length in floating point and can come out an element
long or short. `np.array([1.0, None])` silently becomes an
object array. `np.resize` repeats the data to fill the new
shape instead of padding. `arr[[0, 0]] += 1` adds once, not
twice. `np.where(mask, 1 / arr, 0)` divides by the zeros
the mask was guarding against, because both branches are
evaluated before the choosing happens. `np.sin(90)` is the
sine of 90 radians. And a shelf of names that worked for a
decade — `np.float_`, `np.NaN`, `np.alltrue`, `np.trapz`,
`interpolation=` on `np.percentile` — were removed,
deprecated, or renamed in NumPy 2.0, so code that ran last
year raises on this year's environment.

numpy-traps parses Python source with the standard library
`ast` module and flags the shapes that produce those bugs,
explaining in plain English what NumPy actually does with
the code and what to write instead: `np.isnan(x)` for the
NaN check, `np.add.at` for duplicate fancy indices,
`np.linalg.solve` instead of inverting a matrix just to
multiply by it, `default_rng` instead of the legacy global
random state, `method=` instead of `interpolation=`. Point
it at files, a directory, or stdin. Standard-library
Python 3.9+, no dependencies — it does not even need NumPy
installed — and it never imports or executes the code it
scans, which matters here: `allow_pickle` loads and
removed names are exactly the lines you do not want running
while you audit them.

This complements ruff, mypy, and pyright; it does not
replace them. A linter knows style and unused imports, a
checker knows types across files, and neither knows that
`x == np.nan` is always False or that a chained fancy
index writes into a copy. Detection here is name- and
shape-based: a call spelled `np.something` (or
`numpy.something`, or a name from `from numpy import ...`)
is taken to be NumPy's, and a variable assigned from a
NumPy constructor, or annotated `ndarray`, is taken to
hold an array. That trade buys a pass over code with no
environment resolved and no imports followed. Rules that
need a value — a literal out of `int8` range, a float step
in `arange`, an `xp` that does not increase — only fire on
literals. `np.isnan(arr)`, `arr[arr > 0] = 0` in one
subscript, `arr = np.append(arr, row)`, `(arr > 0) &
(arr < 3)` with the parentheses, and `np.load(path)` with
the default `allow_pickle=False` are all left alone,
because all of those are fine.

It's not on PyPI. Install it from GitHub:

```bash
pip install git+https://github.com/Doooo4love/numpy-traps
numpy-traps signal_pipeline.py
```

Or clone it and run from the checkout:

```bash
git clone https://github.com/Doooo4love/numpy-traps
cd numpy-traps
python3 -m numpy_traps signal_pipeline.py
```

## What it looks like

There's a deliberately trap-laden signal pipeline in
`examples/`. Checking it (output trimmed) gives:

```console
$ numpy-traps examples/signal_pipeline.py
...
examples/signal_pipeline.py:29:15: error NP021 load-allow-pickle: np.load with allow_pickle=True: a .npy/.npz saved with object arrays contains pickled Python objects, and unpickling is arbitrary code execution -- whoever produced the file runs code in your process the moment it loads, before any of your checks. Only allow it for files you produced yourself and trust like code; for anything else keep the default False and store plain numeric arrays
...
examples/signal_pipeline.py:38:7: warning NP002 nan-equality: comparison against NaN with ==: NaN is not equal to anything, including itself, so this is always False -- the missing-value check never fires and the NaN flows on into means, sorts and reports. Use np.isnan(x) for arrays and math.isnan(x) for scalars
...
examples/signal_pipeline.py:49:4: warning NP014 chained-fancy-index-assignment: chained indexing assignment: the inner boolean/fancy index returns a copy, not a view, so this assignment writes into a temporary that is immediately discarded and the original array does not change -- no error, just a silent no-op. Combine the indices into one subscript (arr[mask] = ... with the selection built into the mask), or use np.where / np.put to write through
...
examples/signal_pipeline.py:60:16: warning NP019 broadcasting-shape-surprise: broadcasting a (3, 1) column against a (3,) row vector: NumPy aligns trailing dimensions, so the result is a (3, 3) matrix of every pairwise combination, not an elementwise (3,) result -- the classic way a residuals vector quietly becomes a square matrix that then 'works' through sums and means. If pairwise is intended, a comment saying so earns its keep; otherwise flatten/reshape one side so both are (3,)
...
numpy-traps: 1 file(s), 8 error(s), 33 warning(s), 11 info
```

## Usage

```bash
numpy-traps signal_pipeline.py          # one file
numpy-traps a.py b.py                   # several
numpy-traps src/                        # a directory: *.py, recursively
numpy-traps - < signal_pipeline.py      # stdin
numpy-traps --json signal_pipeline.py   # machine-readable findings
numpy-traps --format json signal_pipeline.py  # same thing
numpy-traps --min-severity warning src/ # drop the info findings
numpy-traps --min-severity error src/   # only the hard failures
```

Findings print as `file:line:col: severity CODE rule-id:
explanation`, followed by a one-line summary. Rule codes
(`NP021` and friends) are stable, so a CI baseline can key
on them even if a message is reworded later. Exit codes: 0
if everything is clean (info findings don't count), 1 if
any warning or error trap was found, 2 for usage problems
and unreadable files. `--min-severity` filters findings
before counting, so filtered-out findings do not affect
the exit code either; `--min-severity error` in CI and the
full run locally is a reasonable split. A file that does
not parse is reported as an `NP001` finding rather than
silently skipped. Directory scans skip `.git`,
`__pycache__`, `venv`/`.venv` and friends.

There is also a small library API if you want findings in
your own tooling:

```python
from numpy_traps import scan_text, scan_file, RULES

for finding in scan_file("signal_pipeline.py"):
    print(finding.code, finding.severity, finding.message)
```

## What it checks

| Code | Rule | Severity | What it catches |
| --- | --- | --- | --- |
| `NP001` | `syntax-error` | error | The file does not parse, so nothing in it was scanned; reported instead of skipped |
| `NP002` | `nan-equality` | warning | `x == np.nan` (always False) and `x != np.nan` (always True), including `float("nan")`. NaN is unequal to itself; use `np.isnan` / `math.isnan` |
| `NP003` | `array-none-comparison` | warning | `arr == None` on a known array: an elementwise comparison producing an array, not a missing-value check. `arr is None` tests the variable |
| `NP004` | `array-truth-value` | error | An array or elementwise comparison as an `if`/`while` condition, `bool(arr)`, or an operand of `and`/`or`/`not`: `ValueError` for length > 1, silently the single element for length 1. Say `np.all`/`np.any`/`arr.size` |
| `NP005` | `chained-comparison-on-array` | warning | `0 < arr < 100`: Python reads it as `(0 < arr) and (arr < 100)`, and the `and` hits the ambiguous-truth-value error. Write `(0 < arr) & (arr < 100)` |
| `NP006` | `mutable-array-default` | warning | `def f(window=np.zeros(5))`: built once at `def` time, shared by every call that omits it, so in-place updates leak between calls. Default to `None` |
| `NP007` | `object-dtype-from-mixed-or-none` | warning | `np.array([1.0, None])` or a mixed-type literal with no `dtype`: silent fallback to `dtype=object` (or stringification). Use `np.nan`, separate the columns, or say `dtype=object` |
| `NP008` | `ragged-array-creation` | warning | `np.array([[1, 2], [3]])` with no `dtype=object`: `ValueError` on current NumPy, a silent object array on old NumPy. Pad, keep a list, or pass `dtype=object` |
| `NP009` | `fixed-width-integer-overflow` | warning | `np.int8(200)`, `np.uint8(-1)`, `np.array([1000], dtype=np.int8)`: fixed-width integers wrap instead of raising. Literal values only |
| `NP010` | `float32-accumulation` | info | `np.sum`/`mean`/`var`/... with `dtype=np.float32`: about 7 decimal digits of accumulation, so small contributions vanish. Store float32 if you must, accumulate float64 |
| `NP011` | `empty-reduction` | warning | `np.mean([])`, `np.max(np.array([]))`, `.mean()` on a variable assigned an empty array: NaN with a `RuntimeWarning` for mean-like reductions, `ValueError` for max/argmax. Guard on `size` |
| `NP012` | `discarded-result` | warning | Bare `np.append(arr, row)`, `np.sort(arr)`, `arr.reshape(...)`: these return a new array and change nothing in place, so the result is computed and thrown away |
| `NP013` | `grow-array-in-loop` | info | `np.concatenate`/`append`/`vstack`/... inside a loop: a fresh allocation and full copy per iteration, quadratic growth. Collect pieces in a list, concatenate once |
| `NP014` | `chained-fancy-index-assignment` | warning | `arr[mask][0] = x`, `arr[[0, 2]][0] = x`: the inner fancy/boolean index returns a copy, so the assignment is a silent no-op. One subscript, or `np.where`/`np.put` |
| `NP015` | `duplicate-fancy-index-inplace` | warning | `arr[[0, 0]] += 1`: the buffered update applies once, not once per occurrence. `np.add.at` applies every occurrence |
| `NP016` | `asarray-alias-mutation` | info | Mutating a variable that came from `np.asarray(x)`: asarray avoids copying, so the write may land in the caller's buffer. `np.array` copies by default |
| `NP017` | `inplace-method-returns-none` | warning | `ordered = arr.sort()`, `return arr.fill(0)`, `x = np.random.shuffle(arr)`: in-place operations return `None`. Statement plus original name, or `np.sort`/`permutation` |
| `NP018` | `where-evaluates-both-branches` | warning | `np.where(mask, 1 / arr, 0)` or a user call in a branch: both branches are computed in full before choosing, zeros and side effects included. `np.divide(..., where=)` or mask assignment |
| `NP019` | `broadcasting-shape-surprise` | warning | A literal `(n, 1)` column combined with a literal `(n,)` row: broadcasts to an `(n, n)` pairwise matrix, not an elementwise `(n,)` result |
| `NP020` | `legacy-global-random` | info | `np.random.seed`/`randn`/`choice`/`RandomState` and friends: the legacy global stream, shared process-wide and frozen for compatibility. A local `default_rng(seed)` Generator is the modern spelling |
| `NP021` | `load-allow-pickle` | error | `np.load(..., allow_pickle=True)`: unpickling object arrays is arbitrary code execution by whoever produced the file. Only for files you produced and trust like code |
| `NP022` | `genfromtxt-missing-becomes-nan` | info | `np.genfromtxt` without `filling_values`: missing/unparseable entries silently become NaN, indistinguishable from genuine missing data. Pass it explicitly |
| `NP023` | `string-dtype-truncation` | warning | `np.array(["north"], dtype="<U3")`: fixed-width string dtypes truncate silently (`"nor"`). Literal strings longer than the width only |
| `NP024` | `removed-numpy2-name` | error | `np.float_`, `np.NaN`, `np.Inf`, `np.alltrue`, `np.unicode_`, `np.cumproduct`, and the rest of the NumPy 2.0 removals: `AttributeError` on current NumPy, with the replacement named |
| `NP025` | `matrix-deprecated` | warning | `np.matrix` / `np.asmatrix`: `*` means matmul here and elementwise on ndarrays, always 2-D, kept only for compatibility. Plain array plus `@` |
| `NP026` | `inv-instead-of-solve` | info | `np.linalg.inv(A) @ b`: slower and numerically worse than `np.linalg.solve(A, b)`; `lstsq`/`pinv` for singular systems. Only when the inverse itself is not the deliverable |
| `NP027` | `arange-float-step` | warning | `np.arange(0, 1, 0.1)` and other float arguments: length computed in floating point, endpoint surprises, accumulated rounding. `np.linspace` when the count matters |
| `NP028` | `resize-repeats-data` | info | `np.resize(arr, 10)`: repeats the data to fill the shape and truncates when shrinking — no zero-padding, no size check. `np.tile` if tiling, `np.reshape` if reshaping |
| `NP029` | `frombuffer-read-only` | warning | Assigning into `np.frombuffer(b"...")`: bytes are immutable, so the array is read-only and the assignment raises `ValueError`. `bytearray` or `.copy()` |
| `NP030` | `seterr-ignore-hides-errors` | warning | `np.seterr(all="ignore")` / `errstate(divide="ignore")`: divide-by-zero, overflow, and invalid results become silent inf/NaN. Scope narrowly and comment why |
| `NP031` | `nan-blind-array-equality` | info | `np.array_equal` / `np.allclose` without `equal_nan=True`: matching NaNs compare as different. `allclose`'s default `atol=1e-08` is also absolute, whatever your scale |
| `NP032` | `degrees-into-trig` | warning | `np.sin(90)`, `np.cos(angle_degrees)`: trig takes radians, so this returns a plausible wrong value. `np.deg2rad` first. Literals beyond one full turn, or degree-named arguments |
| `NP033` | `domain-literal-becomes-nan` | warning | `np.log(-1)`, `np.sqrt(-4)`, `np.log(0)`, `np.arcsin(1.5)`: NaN or -inf with a warning, never an exception. Literal arguments only |
| `NP034` | `exp-overflow-literal` | warning | `np.exp(1000)` / `np.exp2(2000)`: past the float64 limit (about 709.78 / 1024), the result is inf. Log space or clip deliberately. Literals only |
| `NP035` | `interp-xp-not-increasing` | warning | `np.interp(x, [0, 2, 1], fp)`: `interp` assumes `xp` increases and does not check, so values come from the wrong segment silently. Literal `xp` only |
| `NP036` | `polyfit-high-degree` | info | `np.polyfit(x, y, 9)` (degree 6+): monomial-basis fits are ill-conditioned and oscillate between points. Scale x, lower the degree, or `Chebyshev.fit` |
| `NP037` | `percentile-interpolation-kwarg` | warning | `np.percentile(..., interpolation=...)` / `quantile`: renamed to `method=` in NumPy 1.22, deprecated, then removed. The values carry over unchanged |
| `NP038` | `deprecated-function-name` | warning | `np.trapz` (now `np.trapezoid`) and `np.in1d` (now `np.isin`): deprecated since NumPy 2.0, removed in a later release |
| `NP039` | `datetime64-now-naive` | info | `np.datetime64("now")` / `"today"`: current UTC as a timezone-naive value, so mixing it with local timestamps shifts by your offset silently |
| `NP040` | `datetime64-unit-truncation` | warning | `np.datetime64("2024-06-01T12:30", "D")`: a unit coarser than the value truncates the time of day away silently |
| `NP041` | `small-int-accumulation` | warning | `np.sum(arr, dtype=np.int8)` and friends (int32 and narrower): accumulation wraps in that width. The platform-int default is also int32 on Windows; say `dtype=np.int64` |
| `NP042` | `nan-in-extremum-reduction` | warning | `np.argmax([1.0, np.nan, 2.0])`, `np.max` over a literal containing NaN: NaN wins, so you get NaN or the NaN's index. `nanmax`/`nanargmax` to skip |
| `NP043` | `mask-operator-precedence` | warning | `arr > 0 & arr < 3` without parentheses: `&` binds tighter than comparisons, so it parses as a chained comparison against `0 & arr`. Parenthesize each comparison |
| `NP044` | `array-division-by-zero` | warning | `arr / 0`, or division by an array literal containing zero: inf/NaN with at most a warning, never `ZeroDivisionError`. Mask, clip, or `np.divide(..., where=)` |

## What it is not

It is not a type checker, a style guide, a performance
profiler, or a substitute for testing numerical code
against known answers. It will not tell you whether your
broadcasting is the broadcasting you meant in general —
only the literal column-against-row shape is judged —
whether `float32` storage is precise enough for your
domain, whether a `default_rng` seed policy is sound, or
whether the NaNs in your data should be dropped, filled,
or modeled. DataFrame-shaped traps (chained assignment on
columns, `inplace=True`, mask `and`/`or` on Series) are a
sibling tool's territory; this one is about `np.*` and
ndarrays. It finds the places where NumPy's silence —
wrapping, truncating, broadcasting, copying, evaluating
both branches, returning NaN instead of raising — turns a
plausible-looking line into a wrong answer, and explains
what each one costs.

## Deliberately not flagged

Some shapes look like traps and are not, and flagging them
would train people to ignore the tool:

- `np.isnan(arr)`, `arr is None`, `np.all(arr > 0)`,
  `arr.size`, `len(arr)` as conditions. The contract
  working as written.
- `arr[mask] = x` in one subscript, `grid[0][1] = x` basic
  indexing (a view, so the write lands), `arr.sort()` as a
  statement, `arr = np.append(arr, row)`.
- `(arr > 0) & (arr < 3)` with parentheses, and
  `np.where(mask, np.abs(arr), 0)` where the branch is a
  pure NumPy call with no division.
- `np.load(path)` with the default `allow_pickle=False`,
  `np.genfromtxt(..., filling_values=...)` spelled out,
  `np.array([...], dtype=object)` where objects are the
  stated intent.
- `rng = np.random.default_rng(seed)` and Generator
  methods, `np.linalg.solve`/`lstsq`, `np.linspace`,
  `np.trapezoid`, `np.isin`, `method=` on `percentile`.
- Float32 storage (`np.zeros(3, dtype=np.float32)`): only
  float32 *accumulation* is noted, and only as info.
  `np.sum([])` is 0.0, a defined identity, so empty sums
  are not flagged even though empty means are.
- Anything whose value the scanner cannot see: a variable
  denominator, a computed `xp`, a degree passed in as a
  parameter. Literal-only rules stay literal-only.

## Limitations

Honest ones, so you know where the edges are:

- Detection is name- and shape-based only. It never
  imports or executes scanned code, has no types and no
  dataflow, and follows no imports into other files.
  `np`/`numpy` are assumed to mean NumPy even without a
  visible import, so a local variable named `np` holding
  something else will be judged as NumPy. A variable
  assigned from a NumPy constructor anywhere in the file
  is treated as an array everywhere in the file, across
  scopes — a same-named parameter in another function
  inherits the judgment.
- The flip side: arrays that arrive from other modules,
  unannotated function parameters, `getattr` construction,
  and results of user functions are invisible, so
  `if data:` on a parameter nobody annotated is not
  flagged. Annotating parameters `np.ndarray` opts them
  in.
- Several checks are deliberately narrow. `NP019` only
  sees literal shapes from constructors in the same file;
  `NP009`, `NP023`, `NP033`–`NP035`, and `NP042` only see
  literals; `NP016` and `NP029` only see mutation of a
  name assigned in the same file. Cross-function versions
  of all of these are out of reach without dataflow, and
  the narrow versions keep false positives low.
- Version rules (`NP024`, `NP037`, `NP038`) assume a
  current NumPy. On a pinned NumPy 1.x environment,
  `np.float_` still runs (with a deprecation warning) and
  `interpolation=` still works; the findings are then
  advance notice rather than breakage, which is why
  `NP038` is a warning and not an error.
- Info rules (`NP010`, `NP013`, `NP016`, `NP020`, `NP022`,
  `NP026`, `NP028`, `NP031`, `NP036`, `NP039`) are
  heuristics about surprise, not bugs: a deliberate
  `np.resize` tiling, a legacy `RandomState` reproducing
  a published stream, an explicit inverse that really is
  the deliverable, and a `genfromtxt` whose NaNs are the
  point are all legitimate, and the rules cannot know.
  They do not affect the exit code.
- Only `*.py` files are picked up when scanning a
  directory. Notebooks have to be exported or piped in
  through stdin.

## Contributing

Issues and pull requests are welcome. A new rule needs a
positive and a negative test, a stable `NP` code (take the
next free number; codes are never reused), and a message
that explains the actual behavior — what NumPy does with
the code, silently or otherwise — plus the fix. Rules that
would fire on ordinary mask arithmetic, deliberate
`dtype=object`, or `default_rng` code will be asked to
narrow themselves by name or shape first; keeping false
positives low is the whole point.

## Development

```bash
python3 -m unittest discover -s tests -v
# or, if you have pytest:
python3 -m pytest tests/
```

MIT licensed.
