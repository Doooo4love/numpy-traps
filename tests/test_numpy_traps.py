import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from numpy_traps import RULES, main, scan_file, scan_text  # noqa: E402
from numpy_traps.cli import SEVERITIES  # noqa: E402

PRELUDE = "import numpy as np\narr = np.array([1.0, 2.0, 3.0])\n"


def codes(source, filename="<stdin>"):
    return [f.code for f in scan_text(source, filename=filename)]


def run_cli(argv, stdin_text=None):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        if stdin_text is None:
            rc = main(argv)
        else:
            with mock.patch.object(sys, "stdin",
                                   io.StringIO(stdin_text)):
                rc = main(argv)
    return rc, out.getvalue(), err.getvalue()


class SyntaxErrorRule(unittest.TestCase):
    def test_unparseable(self):
        self.assertIn("NP001", codes("def broken(:\n"))

    def test_clean(self):
        self.assertNotIn("NP001", codes("x = 1\n"))

    def test_syntax_error_is_only_finding(self):
        self.assertEqual(codes("def broken(:\n"), ["NP001"])


class NanEquality(unittest.TestCase):
    def test_eq_nan(self):
        self.assertIn("NP002", codes(PRELUDE + "x = arr == np.nan\n"))

    def test_neq_nan(self):
        self.assertIn("NP002", codes("ok = value != np.nan\n"))

    def test_float_nan(self):
        self.assertIn("NP002", codes("ok = x == float('nan')\n"))

    def test_isnan_ok(self):
        self.assertNotIn("NP002", codes(PRELUDE + "m = np.isnan(arr)\n"))

    def test_plain_equality_ok(self):
        self.assertNotIn("NP002", codes(PRELUDE + "m = arr == 2.0\n"))


class ArrayNoneComparison(unittest.TestCase):
    def test_eq_none(self):
        self.assertIn("NP003", codes(PRELUDE + "m = arr == None\n"))

    def test_neq_none(self):
        self.assertIn("NP003", codes(PRELUDE + "m = arr != None\n"))

    def test_is_none_ok(self):
        self.assertNotIn("NP003", codes(PRELUDE + "m = arr is None\n"))

    def test_unknown_name_not_judged(self):
        self.assertNotIn("NP003", codes("m = thing == None\n"))


class ArrayTruthValue(unittest.TestCase):
    def test_if_array(self):
        src = PRELUDE + "if arr:\n    pass\n"
        self.assertIn("NP004", codes(src))

    def test_if_comparison(self):
        src = PRELUDE + "if arr > 0:\n    pass\n"
        self.assertIn("NP004", codes(src))

    def test_bool_call(self):
        self.assertIn("NP004", codes(PRELUDE + "x = bool(arr)\n"))

    def test_and_operand(self):
        src = PRELUDE + "x = ready and arr\n"
        self.assertIn("NP004", codes(src))

    def test_not_array(self):
        self.assertIn("NP004", codes(PRELUDE + "x = not arr\n"))

    def test_annotated_param(self):
        src = ("import numpy as np\n"
               "def f(data: np.ndarray):\n"
               "    if data:\n        pass\n")
        self.assertIn("NP004", codes(src))

    def test_all_ok(self):
        src = PRELUDE + "if np.all(arr > 0):\n    pass\n"
        self.assertNotIn("NP004", codes(src))

    def test_size_ok(self):
        src = PRELUDE + "if arr.size:\n    pass\n"
        self.assertNotIn("NP004", codes(src))

    def test_len_ok(self):
        src = PRELUDE + "if len(arr):\n    pass\n"
        self.assertNotIn("NP004", codes(src))

    def test_mask_and_ok(self):
        src = PRELUDE + "m = (arr > 0) & (arr < 3)\n"
        self.assertNotIn("NP004", codes(src))


class ChainedComparison(unittest.TestCase):
    def test_chained(self):
        self.assertIn("NP005", codes(PRELUDE + "m = 0 < arr < 3\n"))

    def test_scalar_chain_ok(self):
        self.assertNotIn("NP005", codes("m = 0 < x < 3\n"))

    def test_mask_spelling_ok(self):
        src = PRELUDE + "m = (0 < arr) & (arr < 3)\n"
        self.assertNotIn("NP005", codes(src))


class MutableArrayDefault(unittest.TestCase):
    def test_zeros_default(self):
        src = "import numpy as np\ndef f(a=np.zeros(3)):\n    pass\n"
        self.assertIn("NP006", codes(src))

    def test_kwonly_default(self):
        src = ("import numpy as np\n"
               "def f(*, a=np.array([1])):\n    pass\n")
        self.assertIn("NP006", codes(src))

    def test_none_sentinel_ok(self):
        src = "import numpy as np\ndef f(a=None):\n    pass\n"
        self.assertNotIn("NP006", codes(src))

    def test_scalar_default_ok(self):
        src = "import numpy as np\ndef f(scale=1.0):\n    pass\n"
        self.assertNotIn("NP006", codes(src))


class ObjectDtype(unittest.TestCase):
    def test_none_in_list(self):
        src = "import numpy as np\na = np.array([1.0, None])\n"
        self.assertIn("NP007", codes(src))

    def test_mixed_types(self):
        src = "import numpy as np\na = np.array([1, 'two'])\n"
        self.assertIn("NP007", codes(src))

    def test_explicit_object_ok(self):
        src = ("import numpy as np\n"
               "a = np.array([1, None], dtype=object)\n")
        self.assertNotIn("NP007", codes(src))

    def test_numeric_list_ok(self):
        src = "import numpy as np\na = np.array([1, 2.5, 3])\n"
        self.assertNotIn("NP007", codes(src))

    def test_nan_instead_of_none_ok(self):
        src = "import numpy as np\na = np.array([1.0, np.nan])\n"
        self.assertNotIn("NP007", codes(src))


class RaggedArray(unittest.TestCase):
    def test_ragged(self):
        src = "import numpy as np\na = np.array([[1, 2], [3]])\n"
        self.assertIn("NP008", codes(src))

    def test_ragged_explicit_object_ok(self):
        src = ("import numpy as np\n"
               "a = np.array([[1, 2], [3]], dtype=object)\n")
        self.assertNotIn("NP008", codes(src))

    def test_rectangular_ok(self):
        src = "import numpy as np\na = np.array([[1, 2], [3, 4]])\n"
        self.assertNotIn("NP008", codes(src))


class FixedWidthOverflow(unittest.TestCase):
    def test_int8_too_big(self):
        self.assertIn("NP009", codes("x = np.int8(200)\n"))

    def test_uint8_negative(self):
        self.assertIn("NP009", codes("x = np.uint8(-1)\n"))

    def test_array_dtype_literal(self):
        src = "import numpy as np\na = np.array([1000], dtype=np.int8)\n"
        self.assertIn("NP009", codes(src))

    def test_in_range_ok(self):
        self.assertNotIn("NP009", codes("x = np.int8(100)\n"))

    def test_int64_not_judged(self):
        self.assertNotIn("NP009", codes("x = np.int64(200)\n"))


class Float32Accumulation(unittest.TestCase):
    def test_sum_float32(self):
        src = PRELUDE + "t = np.sum(arr, dtype=np.float32)\n"
        self.assertIn("NP010", codes(src))

    def test_mean_float32_string(self):
        src = PRELUDE + "t = np.mean(arr, dtype='float32')\n"
        self.assertIn("NP010", codes(src))

    def test_method_float32(self):
        src = PRELUDE + "t = arr.sum(dtype=np.float32)\n"
        self.assertIn("NP010", codes(src))

    def test_float64_ok(self):
        src = PRELUDE + "t = np.sum(arr, dtype=np.float64)\n"
        self.assertNotIn("NP010", codes(src))

    def test_storage_float32_ok(self):
        src = "import numpy as np\na = np.zeros(3, dtype=np.float32)\n"
        self.assertNotIn("NP010", codes(src))


class EmptyReduction(unittest.TestCase):
    def test_mean_empty_list(self):
        self.assertIn("NP011", codes("m = np.mean([])\n"))

    def test_max_empty_array(self):
        src = "import numpy as np\nm = np.max(np.array([]))\n"
        self.assertIn("NP011", codes(src))

    def test_argmax_empty_var(self):
        src = ("import numpy as np\nempty = np.zeros(0)\n"
               "i = np.argmax(empty)\n")
        self.assertIn("NP011", codes(src))

    def test_method_on_empty_var(self):
        src = ("import numpy as np\nempty = np.array([])\n"
               "m = empty.mean()\n")
        self.assertIn("NP011", codes(src))

    def test_nonempty_ok(self):
        self.assertNotIn("NP011", codes(PRELUDE + "m = np.mean(arr)\n"))

    def test_sum_empty_ok(self):
        # sum of empty is 0.0, a defined identity.
        self.assertNotIn("NP011", codes("m = np.sum([])\n"))


class DiscardedResult(unittest.TestCase):
    def test_append_discarded(self):
        self.assertIn("NP012", codes(PRELUDE + "np.append(arr, 4.0)\n"))

    def test_sort_discarded(self):
        self.assertIn("NP012", codes(PRELUDE + "np.sort(arr)\n"))

    def test_reshape_method_discarded(self):
        self.assertIn("NP012", codes(PRELUDE + "arr.reshape(3, 1)\n"))

    def test_append_assigned_ok(self):
        src = PRELUDE + "arr = np.append(arr, 4.0)\n"
        self.assertNotIn("NP012", codes(src))

    def test_inplace_sort_ok(self):
        self.assertNotIn("NP012", codes(PRELUDE + "arr.sort()\n"))


class GrowInLoop(unittest.TestCase):
    def test_concatenate_in_loop(self):
        src = (PRELUDE + "for v in arr:\n"
               "    arr = np.concatenate([arr, [v]])\n")
        self.assertIn("NP013", codes(src))

    def test_append_in_while(self):
        src = (PRELUDE + "while arr.size < 9:\n"
               "    arr = np.append(arr, 1.0)\n")
        self.assertIn("NP013", codes(src))

    def test_concatenate_outside_loop_ok(self):
        src = PRELUDE + "both = np.concatenate([arr, arr])\n"
        self.assertNotIn("NP013", codes(src))

    def test_list_append_in_loop_ok(self):
        src = "parts = []\nfor v in range(3):\n    parts.append(v)\n"
        self.assertNotIn("NP013", codes(src))


class ChainedFancyAssignment(unittest.TestCase):
    def test_mask_chained(self):
        src = PRELUDE + "arr[arr > 1][0] = 99.0\n"
        self.assertIn("NP014", codes(src))

    def test_list_chained(self):
        src = PRELUDE + "arr[[0, 2]][0] = 99.0\n"
        self.assertIn("NP014", codes(src))

    def test_single_mask_assign_ok(self):
        src = PRELUDE + "arr[arr > 1] = 99.0\n"
        self.assertNotIn("NP014", codes(src))

    def test_basic_index_chain_ok(self):
        src = ("import numpy as np\ngrid = np.zeros((2, 2))\n"
               "grid[0][1] = 5.0\n")
        self.assertNotIn("NP014", codes(src))


class DuplicateFancyInplace(unittest.TestCase):
    def test_duplicate_augassign(self):
        src = PRELUDE + "arr[[0, 0]] += 1.0\n"
        self.assertIn("NP015", codes(src))

    def test_unique_indices_ok(self):
        src = PRELUDE + "arr[[0, 1]] += 1.0\n"
        self.assertNotIn("NP015", codes(src))

    def test_plain_assign_not_flagged(self):
        src = PRELUDE + "arr[[0, 0]] = 1.0\n"
        self.assertNotIn("NP015", codes(src))

    def test_add_at_ok(self):
        src = PRELUDE + "np.add.at(arr, [0, 0], 1.0)\n"
        self.assertNotIn("NP015", codes(src))


class AsarrayAliasMutation(unittest.TestCase):
    def test_alias_mutated(self):
        src = (PRELUDE + "view = np.asarray(arr)\nview[0] = 9.0\n")
        self.assertIn("NP016", codes(src))

    def test_alias_read_only_ok(self):
        src = PRELUDE + "view = np.asarray(arr)\nprint(view[0])\n"
        self.assertNotIn("NP016", codes(src))

    def test_array_copy_mutated_ok(self):
        src = PRELUDE + "copy = np.array(arr)\ncopy[0] = 9.0\n"
        self.assertNotIn("NP016", codes(src))


class InplaceReturnsNone(unittest.TestCase):
    def test_sort_assigned(self):
        src = PRELUDE + "ordered = arr.sort()\n"
        self.assertIn("NP017", codes(src))

    def test_shuffle_assigned(self):
        src = PRELUDE + "shuffled = np.random.shuffle(arr)\n"
        self.assertIn("NP017", codes(src))

    def test_fill_returned(self):
        src = PRELUDE + "def f():\n    return arr.fill(0.0)\n"
        self.assertIn("NP017", codes(src))

    def test_sort_statement_ok(self):
        self.assertNotIn("NP017", codes(PRELUDE + "arr.sort()\n"))

    def test_np_sort_assigned_ok(self):
        src = PRELUDE + "ordered = np.sort(arr)\n"
        self.assertNotIn("NP017", codes(src))


class WhereEagerBranches(unittest.TestCase):
    def test_division_branch(self):
        src = PRELUDE + "safe = np.where(arr > 0, 1.0 / arr, 0.0)\n"
        self.assertIn("NP018", codes(src))

    def test_user_call_branch(self):
        src = PRELUDE + "picked = np.where(arr > 0, transform(arr), 0.0)\n"
        self.assertIn("NP018", codes(src))

    def test_plain_values_ok(self):
        src = PRELUDE + "picked = np.where(arr > 0, arr, 0.0)\n"
        self.assertNotIn("NP018", codes(src))

    def test_np_call_branch_ok(self):
        src = PRELUDE + "picked = np.where(arr > 0, np.abs(arr), 0.0)\n"
        self.assertNotIn("NP018", codes(src))


class BroadcastingSurprise(unittest.TestCase):
    def test_column_minus_row(self):
        src = ("import numpy as np\ncol = np.zeros((3, 1))\n"
               "row = np.arange(3)\nout = col - row\n")
        self.assertIn("NP019", codes(src))

    def test_row_minus_column(self):
        src = ("import numpy as np\ncol = np.zeros((4, 1))\n"
               "row = np.linspace(0, 1, 4)\nout = row + col\n")
        self.assertIn("NP019", codes(src))

    def test_same_shape_ok(self):
        src = ("import numpy as np\na = np.zeros(3)\n"
               "b = np.ones(3)\nout = a - b\n")
        self.assertNotIn("NP019", codes(src))

    def test_column_plus_scalar_ok(self):
        src = "import numpy as np\ncol = np.zeros((3, 1))\nout = col + 1\n"
        self.assertNotIn("NP019", codes(src))

    def test_unknown_shapes_ok(self):
        src = PRELUDE + "out = arr - other\n"
        self.assertNotIn("NP019", codes(src))


class LegacyGlobalRandom(unittest.TestCase):
    def test_seed(self):
        self.assertIn("NP020", codes("np.random.seed(42)\n"))

    def test_randn(self):
        self.assertIn("NP020", codes("x = np.random.randn(10)\n"))

    def test_random_state(self):
        self.assertIn("NP020", codes("rng = np.random.RandomState(0)\n"))

    def test_default_rng_ok(self):
        src = "import numpy as np\nrng = np.random.default_rng(42)\n"
        self.assertNotIn("NP020", codes(src))

    def test_generator_method_ok(self):
        src = ("import numpy as np\nrng = np.random.default_rng(1)\n"
               "x = rng.standard_normal(10)\n")
        self.assertNotIn("NP020", codes(src))


class LoadAllowPickle(unittest.TestCase):
    def test_allow_pickle_true(self):
        src = "data = np.load('f.npy', allow_pickle=True)\n"
        self.assertIn("NP021", codes(src))

    def test_allow_pickle_false_ok(self):
        src = "data = np.load('f.npy', allow_pickle=False)\n"
        self.assertNotIn("NP021", codes(src))

    def test_default_ok(self):
        self.assertNotIn("NP021", codes("data = np.load('f.npy')\n"))

    def test_from_import_load(self):
        src = ("from numpy import load\n"
               "data = load('f.npy', allow_pickle=True)\n")
        self.assertIn("NP021", codes(src))


class GenfromtxtMissing(unittest.TestCase):
    def test_no_filling_values(self):
        src = "t = np.genfromtxt('f.csv', delimiter=',')\n"
        self.assertIn("NP022", codes(src))

    def test_filling_values_ok(self):
        src = "t = np.genfromtxt('f.csv', filling_values=0.0)\n"
        self.assertNotIn("NP022", codes(src))

    def test_loadtxt_not_flagged(self):
        self.assertNotIn("NP022", codes("t = np.loadtxt('f.csv')\n"))


class StringTruncation(unittest.TestCase):
    def test_truncating_dtype(self):
        src = ("import numpy as np\n"
               "a = np.array(['north', 'south'], dtype='<U3')\n")
        self.assertIn("NP023", codes(src))

    def test_wide_enough_ok(self):
        src = ("import numpy as np\n"
               "a = np.array(['north'], dtype='<U10')\n")
        self.assertNotIn("NP023", codes(src))

    def test_no_dtype_ok(self):
        src = "import numpy as np\na = np.array(['north', 'south'])\n"
        self.assertNotIn("NP023", codes(src))


class RemovedNumpy2Name(unittest.TestCase):
    def test_float_underscore(self):
        self.assertIn("NP024", codes("x = np.float_(1.0)\n"))

    def test_nan_alias(self):
        self.assertIn("NP024", codes("x = np.NaN\n"))

    def test_alltrue(self):
        self.assertIn("NP024", codes(PRELUDE + "ok = np.alltrue(arr)\n"))

    def test_modern_names_ok(self):
        src = PRELUDE + "x = np.float64(1.0)\ny = np.nan\nok = np.all(arr)\n"
        self.assertNotIn("NP024", codes(src))

    def test_from_import_removed(self):
        src = "from numpy import float_\nx = float_(1.0)\n"
        self.assertIn("NP024", codes(src))


class MatrixDeprecated(unittest.TestCase):
    def test_matrix(self):
        self.assertIn("NP025", codes("m = np.matrix([[1, 2]])\n"))

    def test_asmatrix(self):
        self.assertIn("NP025", codes(PRELUDE + "m = np.asmatrix(arr)\n"))

    def test_plain_array_ok(self):
        src = "import numpy as np\nm = np.array([[1, 2]])\n"
        self.assertNotIn("NP025", codes(src))


class InvInsteadOfSolve(unittest.TestCase):
    def test_inv(self):
        src = "x = np.linalg.inv(a) @ b\n"
        self.assertIn("NP026", codes(src))

    def test_solve_ok(self):
        src = "x = np.linalg.solve(a, b)\n"
        self.assertNotIn("NP026", codes(src))

    def test_lstsq_ok(self):
        src = "x, *_ = np.linalg.lstsq(a, b, rcond=None)\n"
        self.assertNotIn("NP026", codes(src))


class ArangeFloatStep(unittest.TestCase):
    def test_float_step(self):
        self.assertIn("NP027", codes("x = np.arange(0, 1, 0.1)\n"))

    def test_float_stop(self):
        self.assertIn("NP027", codes("x = np.arange(0.0, 10.0)\n"))

    def test_int_arange_ok(self):
        self.assertNotIn("NP027", codes("x = np.arange(10)\n"))

    def test_linspace_ok(self):
        self.assertNotIn("NP027", codes("x = np.linspace(0, 1, 11)\n"))


class ResizeRepeats(unittest.TestCase):
    def test_resize(self):
        src = PRELUDE + "grown = np.resize(arr, 10)\n"
        self.assertIn("NP028", codes(src))

    def test_reshape_ok(self):
        src = PRELUDE + "grid = np.reshape(arr, (3, 1))\n"
        self.assertNotIn("NP028", codes(src))

    def test_tile_ok(self):
        src = PRELUDE + "tiled = np.tile(arr, 2)\n"
        self.assertNotIn("NP028", codes(src))


class FrombufferReadOnly(unittest.TestCase):
    def test_mutating_bytes_buffer(self):
        src = ("import numpy as np\n"
               "buf = np.frombuffer(b'\\x01\\x02', dtype=np.uint8)\n"
               "buf[0] = 9\n")
        self.assertIn("NP029", codes(src))

    def test_reading_ok(self):
        src = ("import numpy as np\n"
               "buf = np.frombuffer(b'\\x01\\x02', dtype=np.uint8)\n"
               "print(buf[0])\n")
        self.assertNotIn("NP029", codes(src))

    def test_bytearray_not_flagged(self):
        src = ("import numpy as np\nraw = bytearray(b'\\x01\\x02')\n"
               "buf = np.frombuffer(raw, dtype=np.uint8)\nbuf[0] = 9\n")
        self.assertNotIn("NP029", codes(src))


class SeterrIgnore(unittest.TestCase):
    def test_seterr_all_ignore(self):
        self.assertIn("NP030", codes("np.seterr(all='ignore')\n"))

    def test_errstate_divide_ignore(self):
        src = "with np.errstate(divide='ignore'):\n    pass\n"
        self.assertIn("NP030", codes(src))

    def test_seterr_raise_ok(self):
        self.assertNotIn("NP030", codes("np.seterr(all='raise')\n"))

    def test_errstate_warn_ok(self):
        src = "with np.errstate(divide='warn'):\n    pass\n"
        self.assertNotIn("NP030", codes(src))


class NanBlindEquality(unittest.TestCase):
    def test_array_equal(self):
        src = PRELUDE + "same = np.array_equal(arr, arr)\n"
        self.assertIn("NP031", codes(src))

    def test_allclose(self):
        src = PRELUDE + "close = np.allclose(arr, arr)\n"
        self.assertIn("NP031", codes(src))

    def test_equal_nan_ok(self):
        src = PRELUDE + "same = np.array_equal(arr, arr, equal_nan=True)\n"
        self.assertNotIn("NP031", codes(src))

    def test_isclose_not_flagged(self):
        src = PRELUDE + "close = np.isclose(arr, arr)\n"
        self.assertNotIn("NP031", codes(src))


class DegreesIntoTrig(unittest.TestCase):
    def test_literal_degrees(self):
        self.assertIn("NP032", codes("s = np.sin(90)\n"))

    def test_named_degrees(self):
        self.assertIn("NP032", codes("s = np.cos(angle_degrees)\n"))

    def test_deg2rad_ok(self):
        self.assertNotIn("NP032", codes("s = np.sin(np.deg2rad(90))\n"))

    def test_small_radians_ok(self):
        self.assertNotIn("NP032", codes("s = np.sin(1.0)\n"))

    def test_radians_name_ok(self):
        self.assertNotIn("NP032", codes("s = np.tan(theta_rad)\n"))


class DomainLiteral(unittest.TestCase):
    def test_log_negative(self):
        self.assertIn("NP033", codes("x = np.log(-1.0)\n"))

    def test_sqrt_negative(self):
        self.assertIn("NP033", codes("x = np.sqrt(-4.0)\n"))

    def test_log_zero(self):
        self.assertIn("NP033", codes("x = np.log(0)\n"))

    def test_arcsin_out_of_range(self):
        self.assertIn("NP033", codes("x = np.arcsin(1.5)\n"))

    def test_log_positive_ok(self):
        self.assertNotIn("NP033", codes("x = np.log(2.0)\n"))

    def test_sqrt_zero_ok(self):
        self.assertNotIn("NP033", codes("x = np.sqrt(0)\n"))

    def test_variable_not_judged(self):
        self.assertNotIn("NP033", codes(PRELUDE + "x = np.log(arr)\n"))


class ExpOverflow(unittest.TestCase):
    def test_exp_too_big(self):
        self.assertIn("NP034", codes("x = np.exp(1000.0)\n"))

    def test_exp2_too_big(self):
        self.assertIn("NP034", codes("x = np.exp2(2000)\n"))

    def test_exp_moderate_ok(self):
        self.assertNotIn("NP034", codes("x = np.exp(10.0)\n"))

    def test_exp_variable_ok(self):
        self.assertNotIn("NP034", codes(PRELUDE + "x = np.exp(arr)\n"))


class InterpXpNotIncreasing(unittest.TestCase):
    def test_out_of_order_xp(self):
        src = "y = np.interp(1.5, [0, 2, 1], [0, 20, 10])\n"
        self.assertIn("NP035", codes(src))

    def test_repeated_xp(self):
        src = "y = np.interp(1.5, [0, 1, 1], [0, 10, 10])\n"
        self.assertIn("NP035", codes(src))

    def test_increasing_ok(self):
        src = "y = np.interp(1.5, [0, 1, 2], [0, 10, 20])\n"
        self.assertNotIn("NP035", codes(src))

    def test_variable_xp_ok(self):
        src = PRELUDE + "y = np.interp(1.5, arr, arr)\n"
        self.assertNotIn("NP035", codes(src))


class PolyfitHighDegree(unittest.TestCase):
    def test_degree_nine(self):
        self.assertIn("NP036", codes("c = np.polyfit(x, y, 9)\n"))

    def test_degree_kwarg(self):
        self.assertIn("NP036", codes("c = np.polyfit(x, y, deg=7)\n"))

    def test_low_degree_ok(self):
        self.assertNotIn("NP036", codes("c = np.polyfit(x, y, 2)\n"))


class PercentileInterpolation(unittest.TestCase):
    def test_interpolation_kwarg(self):
        src = PRELUDE + "p = np.percentile(arr, 90, interpolation='linear')\n"
        self.assertIn("NP037", codes(src))

    def test_quantile_interpolation(self):
        src = PRELUDE + "p = np.quantile(arr, 0.9, interpolation='lower')\n"
        self.assertIn("NP037", codes(src))

    def test_method_kwarg_ok(self):
        src = PRELUDE + "p = np.percentile(arr, 90, method='linear')\n"
        self.assertNotIn("NP037", codes(src))


class DeprecatedFunctionName(unittest.TestCase):
    def test_trapz(self):
        self.assertIn("NP038", codes("a = np.trapz(y, x)\n"))

    def test_in1d(self):
        self.assertIn("NP038", codes("h = np.in1d(x, y)\n"))

    def test_trapezoid_ok(self):
        self.assertNotIn("NP038", codes("a = np.trapezoid(y, x)\n"))

    def test_isin_ok(self):
        self.assertNotIn("NP038", codes("h = np.isin(x, y)\n"))


class Datetime64Now(unittest.TestCase):
    def test_now(self):
        self.assertIn("NP039", codes("t = np.datetime64('now')\n"))

    def test_today(self):
        self.assertIn("NP039", codes("t = np.datetime64('today')\n"))

    def test_explicit_date_ok(self):
        src = "t = np.datetime64('2024-06-01')\n"
        self.assertNotIn("NP039", codes(src))


class Datetime64Truncation(unittest.TestCase):
    def test_time_truncated_to_day(self):
        src = "t = np.datetime64('2024-06-01T12:30', 'D')\n"
        self.assertIn("NP040", codes(src))

    def test_fine_unit_ok(self):
        src = "t = np.datetime64('2024-06-01T12:30', 's')\n"
        self.assertNotIn("NP040", codes(src))

    def test_date_only_ok(self):
        src = "t = np.datetime64('2024-06-01', 'D')\n"
        self.assertNotIn("NP040", codes(src))


class SmallIntAccumulation(unittest.TestCase):
    def test_sum_int8(self):
        src = PRELUDE + "t = np.sum(arr, dtype=np.int8)\n"
        self.assertIn("NP041", codes(src))

    def test_cumsum_int32_string(self):
        src = PRELUDE + "t = np.cumsum(arr, dtype='int32')\n"
        self.assertIn("NP041", codes(src))

    def test_method_sum_uint16(self):
        src = PRELUDE + "t = arr.sum(dtype=np.uint16)\n"
        self.assertIn("NP041", codes(src))

    def test_sum_int64_ok(self):
        src = PRELUDE + "t = np.sum(arr, dtype=np.int64)\n"
        self.assertNotIn("NP041", codes(src))

    def test_sum_default_ok(self):
        self.assertNotIn("NP041", codes(PRELUDE + "t = np.sum(arr)\n"))


class NanInExtremum(unittest.TestCase):
    def test_argmax_with_nan(self):
        src = "i = np.argmax([1.0, np.nan, 2.0])\n"
        self.assertIn("NP042", codes(src))

    def test_max_with_nan(self):
        src = "m = np.max([1.0, np.nan])\n"
        self.assertIn("NP042", codes(src))

    def test_nanmax_ok(self):
        src = "m = np.nanmax([1.0, np.nan])\n"
        self.assertNotIn("NP042", codes(src))

    def test_no_nan_ok(self):
        self.assertNotIn("NP042", codes(PRELUDE + "i = np.argmax(arr)\n"))


class MaskPrecedence(unittest.TestCase):
    def test_unparenthesized_mask(self):
        src = PRELUDE + "m = arr > 0 & arr < 3\n"
        self.assertIn("NP043", codes(src))

    def test_or_mask(self):
        src = PRELUDE + "m = arr < 0 | arr > 3\n"
        self.assertIn("NP043", codes(src))

    def test_parenthesized_ok(self):
        src = PRELUDE + "m = (arr > 0) & (arr < 3)\n"
        self.assertNotIn("NP043", codes(src))

    def test_no_double_chained(self):
        # The precedence shape is NP043's, not also NP005's.
        src = PRELUDE + "m = arr > 0 & arr < 3\n"
        self.assertNotIn("NP005", codes(src))


class ArrayDivisionByZero(unittest.TestCase):
    def test_divide_by_literal_zero(self):
        self.assertIn("NP044", codes(PRELUDE + "x = arr / 0\n"))

    def test_divide_by_zero_containing_array(self):
        src = ("import numpy as np\n"
               "x = np.array([1.0, 2.0]) / np.array([1.0, 0.0])\n")
        self.assertIn("NP044", codes(src))

    def test_divide_by_nonzero_ok(self):
        self.assertNotIn("NP044", codes(PRELUDE + "x = arr / 2\n"))

    def test_scalar_division_not_judged(self):
        self.assertNotIn("NP044", codes("x = value / 2\n"))


class RuleRegistry(unittest.TestCase):
    def test_every_rule_has_severity(self):
        self.assertEqual(set(RULES), set(SEVERITIES))

    def test_codes_are_stable_shape(self):
        for code in RULES:
            self.assertRegex(code, r"^NP\d{3}$")

    def test_finding_str_format(self):
        findings = scan_text("x = np.load('f', allow_pickle=True)\n",
                             filename="a.py")
        self.assertTrue(str(findings[0]).startswith(
            "a.py:1:4: error NP021 load-allow-pickle: "))

    def test_alias_import(self):
        src = ("import numpy as npy\n"
               "x = npy.load('f', allow_pickle=True)\n")
        self.assertIn("NP021", codes(src))


class Cli(unittest.TestCase):
    def test_clean_file_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "clean.py")
            with open(path, "w") as fh:
                fh.write("import numpy as np\n"
                         "arr = np.array([1.0, 2.0])\n"
                         "print(np.isnan(arr))\n")
            rc, out, _ = run_cli([path])
        self.assertEqual(rc, 0)
        self.assertIn("0 error(s), 0 warning(s), 0 info", out)

    def test_trap_file_exit_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "trap.py")
            with open(path, "w") as fh:
                fh.write("import numpy as np\n"
                         "x = np.load('f', allow_pickle=True)\n")
            rc, out, _ = run_cli([path])
        self.assertEqual(rc, 1)
        self.assertIn("NP021", out)
        self.assertIn("1 error(s)", out)

    def test_info_only_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "info.py")
            with open(path, "w") as fh:
                fh.write("import numpy as np\n"
                         "np.random.seed(1)\n")
            rc, out, _ = run_cli([path])
        self.assertEqual(rc, 0)
        self.assertIn("1 info", out)

    def test_missing_file_exit_two(self):
        rc, _out, err = run_cli(["/nonexistent/nope.py"])
        self.assertEqual(rc, 2)
        self.assertIn("no such file", err)

    def test_no_paths_exit_two(self):
        with self.assertRaises(SystemExit) as ctx:
            run_cli([])
        self.assertEqual(ctx.exception.code, 2)

    def test_stdin(self):
        rc, out, _ = run_cli(
            ["-"], stdin_text="x = np.float_(1.0)\n")
        self.assertEqual(rc, 1)
        self.assertIn("<stdin>:1:4: error NP024", out)

    def test_stdin_clean(self):
        rc, out, _ = run_cli(["-"], stdin_text="x = 1\n")
        self.assertEqual(rc, 0)
        self.assertIn("1 file(s)", out)

    def test_json_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "trap.py")
            with open(path, "w") as fh:
                fh.write("x = np.load('f', allow_pickle=True)\n")
            rc, out, _ = run_cli(["--json", path])
        self.assertEqual(rc, 1)
        payload = json.loads(out)
        self.assertEqual(payload["files"], 1)
        self.assertEqual(payload["summary"]["error"], 1)
        self.assertEqual(payload["findings"][0]["code"], "NP021")
        self.assertEqual(payload["findings"][0]["rule"],
                         "load-allow-pickle")

    def test_format_json(self):
        rc, out, _ = run_cli(
            ["--format", "json", "-"],
            stdin_text="x = np.float_(1.0)\n")
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads(out)["summary"]["error"], 1)

    def test_min_severity_warning_filters_info(self):
        rc, out, _ = run_cli(
            ["--min-severity", "warning", "-"],
            stdin_text="import numpy as np\nnp.random.seed(1)\n")
        self.assertEqual(rc, 0)
        self.assertNotIn("NP020", out)
        self.assertIn("0 info", out)

    def test_min_severity_error_filters_warning(self):
        rc, out, _ = run_cli(
            ["--min-severity", "error", "-"],
            stdin_text="x = np.arange(0, 1, 0.1)\n")
        self.assertEqual(rc, 0)
        self.assertNotIn("NP027", out)

    def test_directory_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "a.py"), "w") as fh:
                fh.write("x = np.float_(1.0)\n")
            os.mkdir(os.path.join(tmp, "sub"))
            with open(os.path.join(tmp, "sub", "b.py"), "w") as fh:
                fh.write("y = np.NaN\n")
            with open(os.path.join(tmp, "notes.txt"), "w") as fh:
                fh.write("z = np.Inf\n")
            rc, out, _ = run_cli([tmp])
        self.assertEqual(rc, 1)
        self.assertIn("2 file(s), 2 error(s)", out)

    def test_empty_directory_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, _out, err = run_cli([tmp])
        self.assertEqual(rc, 2)
        self.assertIn("no *.py files", err)

    def test_syntax_error_input(self):
        rc, out, _ = run_cli(["-"], stdin_text="def broken(:\n")
        self.assertEqual(rc, 1)
        self.assertIn("NP001", out)

    def test_scan_file_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.py")
            with open(path, "w") as fh:
                fh.write("x = np.trapz(y, x)\n")
            findings = scan_file(path)
        self.assertEqual([f.code for f in findings], ["NP038"])
        self.assertEqual(findings[0].file, path)

    def test_scan_file_missing_raises(self):
        with self.assertRaises(OSError):
            scan_file("/nonexistent/nope.py")

    def test_multiple_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name in ("a.py", "b.py"):
                path = os.path.join(tmp, name)
                with open(path, "w") as fh:
                    fh.write("x = 1\n")
                paths.append(path)
            rc, out, _ = run_cli(paths)
        self.assertEqual(rc, 0)
        self.assertIn("2 file(s)", out)


if __name__ == "__main__":
    unittest.main()
