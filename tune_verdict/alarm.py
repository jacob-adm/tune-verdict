# SPDX-License-Identifier: Apache-2.0
"""The blow-up alarm: when a run's loss says training has gone wrong, stop it."""
import math

STOP_ABOVE = 2.0


def check(kind, loss, start, factor):
    """The reason to stop, or None.

    kind is "training" or "validation"; start is the validation loss before training. A loss that
    is not finite stops the run; so does one above factor x start, unless factor is 0."""
    if not math.isfinite(loss):
        return "%s loss is %s" % (kind, loss)
    if factor and start is not None and start > 0 and loss > factor * start:
        return "%s loss %.3f is above %g x the starting validation loss %.3f" % (
            kind, loss, factor, start)
    return None


class Watch:
    """Checks each loss report of one run, in order; the first validation loss is the start."""

    def __init__(self, factor=STOP_ABOVE):
        self.factor, self.start = factor, None

    def loss(self, kind, value):
        if kind == "validation" and self.start is None:
            self.start = value
        return check(kind, value, self.start, self.factor)
