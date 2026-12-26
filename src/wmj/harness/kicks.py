"""wmj.harness.kicks — seeded kick sequences for a named region and purpose.

In plain words: the worlds know *how* to draw a kick sequence
(`wmj.worlds.actions.kick_sequence`); the harness owns the seeds. This
helper joins the two: for rollout `i` of a given world, region and
purpose ("train-kicks", "eval-kicks" or "benchmark-kicks"), it draws that
rollout's kicks from its own named seed stream, at the world's pinned
kick rate and trained kick size. Every part of the pipeline that needs
kicks — training data, evaluation trials, the drift benchmark — comes
through here, so they cannot drift apart (worlds ADR-W2, cross-cutting
ADR-002 rule 2, design-review-010). In the big-push region, every
evaluation trial and benchmark start begins with a big push at step 1;
training data never does (design-review-011).
"""

from __future__ import annotations

import numbers
from typing import Any

import numpy as np

from wmj.errors import WmjError
from wmj.models.base import SeedSource
from wmj.worlds.actions import kick_sequence, step_probability

KICK_PURPOSES = ("train-kicks", "eval-kicks", "benchmark-kicks")
FORCED_FIRST_PURPOSES = ("eval-kicks", "benchmark-kicks")  # the step-1 kick (worlds ADR-W2/W3, design-review-011)


class KickPurposeError(WmjError):
    """Raised for a kick purpose outside the three pinned ones, or an
    impossible rollout count or horizon.

    A new purpose string would open a new seed stream no test knows
    about — the collision class cross-cutting ADR-002 rule 2 exists to
    prevent (TC-NF1-10).
    """


def seeded_kick_sequences(
    seeds: SeedSource,
    world_name: str,
    world: Any,
    region_name: str,
    band: str,
    purpose: str,
    n: int,
    horizon: int,
) -> np.ndarray:
    """`float64[n, horizon, 1]`: rollout `i` from `seeds.rng_for(world, region, purpose, str(i))`.

    **The step-1 kick (design-review-011, A49 item 3).** For `"eval-kicks"` and `"benchmark-kicks"` in the
    `"out"` band — the action-axis regions, today `out-large-action` — every rollout's step 1 is forced to be
    an out-of-range kick, from that rollout's own draws (`kick_sequence(..., force_first=True)`), so the one
    graded step really is about an unusual lever, and the divergence reference is measured under the same
    kicks as the graded trials. Training kicks (`"train-kicks"`) and the `"in"` band are never forced.
    """
    if not (isinstance(n, numbers.Integral) and not isinstance(n, bool) and n >= 0):
        raise KickPurposeError(f"rollout count {n!r} must be a non-negative int (worlds ADR-W2)")
    if not (
        isinstance(horizon, numbers.Integral) and not isinstance(horizon, bool) and horizon >= 0
    ):
        raise KickPurposeError(f"horizon {horizon!r} must be a non-negative int (worlds ADR-W2)")
    if purpose not in KICK_PURPOSES:
        raise KickPurposeError(
            f"kick purpose {purpose!r} is not one of {list(KICK_PURPOSES)} "
            f"(cross-cutting ADR-002 rule 2, TC-NF1-10)"
        )
    p_step = step_probability(world.kick_rate_per_s, world.dt)
    umax = float(world.regions().training_action_interval[0, 1])
    force_first = purpose in FORCED_FIRST_PURPOSES and band == "out"
    if n == 0:
        return np.zeros((0, horizon, 1))
    return np.stack(
        [
            kick_sequence(
                seeds.rng_for(world_name, region_name, purpose, str(i)),
                horizon=horizon,
                p_step=p_step,
                band=band,
                umax=umax,
                force_first=force_first,
            )
            for i in range(n)
        ]
    ).reshape(n, horizon, 1)
