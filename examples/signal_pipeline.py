"""Signal pipeline -- deliberately trap-laden, do not copy.

Every line here looks reasonable in review and most of them
bite later: a NaN check that can never fire, an append that
grows nothing, a column vector that broadcasts into a
matrix, a pickle load of somebody else's file, names that
NumPy 2.0 removed. Run numpy-traps on this file to see each
one explained. The scanner reads it without importing it,
which is just as well: several lines raise on a current
NumPy and a few would happily run code from a data file.
"""

import numpy as np

RAW_PATH = "uploads/sensor_dump.npy"
LEGACY_GAIN = np.float_(1.25)          # removed in NumPy 2.0
MISSING = np.NaN                       # also removed; np.nan

np.random.seed(42)                     # legacy global state
np.seterr(all="ignore")                # silence everything


def smooth(samples, window=np.zeros(5)):   # shared default
    total = np.sum(samples, dtype=np.float32)
    return samples / total


def load_readings(path=RAW_PATH):
    readings = np.load(path, allow_pickle=True)
    table = np.genfromtxt("readings.csv", delimiter=",")
    labels = np.array(["north", "south"], dtype="<U3")
    mixed = np.array([1.0, None, 3.0])     # object dtype
    ragged = np.array([[1, 2], [3]])       # inhomogeneous
    return readings, table, labels, mixed, ragged


def clean(readings):
    if readings == np.nan:                 # always False
        readings = np.zeros_like(readings)
    if readings == None:                   # elementwise array
        return readings
    if readings:                           # ambiguous truth
        pass
    if 0 < readings < 100:                 # chained compare
        pass
    mask = (readings > 0) & (readings < 100)
    if readings > 0 & readings < 100:      # precedence trap
        pass
    readings[mask][0] = 0.0                # writes into a copy
    readings[[0, 0]] += 1.0                # adds once, not twice
    np.append(readings, 0.0)               # discarded result
    ordered = readings.sort()              # None, sorts in place
    picked = np.where(mask, 1.0 / readings, 0.0)
    return ordered, picked


def summarize(readings):
    column = np.zeros((3, 1))
    row = np.arange(3)
    residuals = column - row               # (3, 3), not (3,)
    empty_mean = np.mean([])
    peak = np.argmax([1.0, np.nan, 2.0])   # index of the NaN
    total = np.sum(readings, dtype=np.int8)
    small = np.int8(200)                   # wraps to -56
    steps = np.arange(0, 1, 0.1)           # float step
    grown = np.resize(readings, 10)        # repeats the data
    same = np.array_equal(readings, readings)
    return residuals, empty_mean, peak, total, small, steps, \
        grown, same


def grow(readings):
    out = np.array([])
    for value in readings:
        out = np.concatenate([out, [value]])   # quadratic
    return out


def convert(angle_degrees, ratio):
    sine = np.sin(90)                      # radians, not degrees
    other = np.sin(angle_degrees)
    logged = np.log(-1.0)                  # NaN, no exception
    huge = np.exp(1000.0)                  # inf, no exception
    clipped = np.arcsin(1.5)               # NaN again
    divided = readings_global / 0
    return sine, other, logged, huge, clipped, divided


readings_global = np.array([1.0, 2.0, 3.0])


def legacy_math(matrix, vector, xs, ys):
    inverse = np.linalg.inv(matrix)
    solution = inverse @ vector
    area = np.trapz(ys, xs)                # deprecated name
    hits = np.in1d(xs, ys)                 # deprecated name
    spread = np.percentile(ys, 90, interpolation="linear")
    coeffs = np.polyfit(xs, ys, 9)         # ill-conditioned
    grid = np.matrix([[1, 2], [3, 4]])     # deprecated class
    stamp = np.datetime64("now")           # naive UTC
    day = np.datetime64("2024-06-01T12:30", "D")
    interp = np.interp(1.5, [0, 2, 1], [0, 20, 10])
    return solution, area, hits, spread, coeffs, grid, stamp, \
        day, interp


def buffers(raw):
    view = np.frombuffer(b"\x01\x02\x03\x04", dtype=np.uint8)
    view[0] = 9                            # read-only buffer
    alias = np.asarray(raw)
    alias[0] = -1.0                        # may mutate raw
    return view, alias


def draw():
    noise = np.random.randn(100)           # legacy global RNG
    return noise
