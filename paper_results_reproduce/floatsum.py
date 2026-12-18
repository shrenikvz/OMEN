"""
The built-in sum() as Python 3.12 computes it, on any Python 3
==============================================================

Python 3.12 made ``sum()`` add floats with Neumaier's compensated summation
(CPython issue gh-100425), so the same script gives sums that differ in the
last bit under Python 3.11 and 3.12.  The paper's aggregation scripts
(``scripts/aggregate.py``, ``scripts/exact_figure_data.py``) ran under Python
3.12.  Summing through ``psum`` reproduces their numbers exactly under either
version, so the aggregates can be regenerated bit for bit in the Python 3.11
environment too.

``_sum312`` follows CPython 3.12's ``builtin_sum_impl`` for a start value of
0:

* integers are added exactly while they fit in a C long;
* the first float switches to the compensated float loop, which also absorbs
  integers;
* anything else continues with plain addition.

The inputs here are values read from JSON (floats and ints).

Usage
-----
    from floatsum import psum

    mean = psum(values) / len(values)

Author: Shrenik Zinage
"""

from __future__ import annotations

import math
import sys
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Range of a C long on the 64-bit platforms the pipeline runs on.
_LONG_MIN, _LONG_MAX = -(2 ** 63), 2 ** 63 - 1


# ---------------------------------------------------------------------------
# Python 3.12 summation
# ---------------------------------------------------------------------------
def _sum312(items: Iterable[Any]) -> Any:
    """
    Sums ``items`` exactly as the built-in ``sum(items)`` of Python 3.12 does.

    The arithmetic below mirrors the C implementation statement for statement;
    the order of the floating-point operations is what makes the result
    bit-identical, so it must not be rearranged.

    Args:
        items: Iterable of numbers (ints, bools, floats, or other addable
            objects)

    Returns:
        The sum, an int when every item is an int and a float otherwise
    """
    it = iter(items)
    total = 0
    for x in it:                                      # exact integer loop
        if (type(x) in (int, bool) and _LONG_MIN <= x <= _LONG_MAX
                and _LONG_MIN <= total + x <= _LONG_MAX):
            total += x
            continue
        total = total + x
        break
    else:
        return total
    if type(total) is not float:
        for x in it:
            total = total + x
        return total
    f, c = total, 0.0
    for x in it:                                      # compensated float loop
        if type(x) is float:
            t = f + x
            c += ((f - t) + x) if abs(f) >= abs(x) else ((x - t) + f)
            f = t
        elif isinstance(x, int) and _LONG_MIN <= x <= _LONG_MAX:
            f += float(x)
        else:
            if c and math.isfinite(c):
                f += c
            total = f + x
            for y in it:
                total = total + y
            return total
    # Adding the compensation must not lose the sign of a negative result or
    # turn inf into NaN.
    if c and math.isfinite(c):
        f += c
    return f


# Python 3.12 and later already sum this way; earlier versions use the port.
psum = sum if sys.version_info >= (3, 12) else _sum312
