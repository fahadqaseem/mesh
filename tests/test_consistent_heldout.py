"""part_order (scripts/shapenet_consistent_heldout.py): winners of coinciding faces are drawn first."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from shapenet_consistent_heldout import part_order  # noqa: E402


def test_chain_is_sorted_by_wins():
    votes = np.zeros((4, 4), int)
    votes[2, 0] = 50      # part 2 shows over part 0
    votes[0, 3] = 10      # part 0 over part 3
    votes[3, 0] = 2       # noise the other way
    order = part_order(votes)
    assert order.index(2) < order.index(0) < order.index(3)
    assert sorted(order) == [0, 1, 2, 3]


def test_cycle_is_broken_by_the_largest_net_margin():
    votes = np.zeros((3, 3), int)
    votes[0, 1], votes[1, 2], votes[2, 0] = 100, 100, 5   # a weak back edge closes the cycle
    order = part_order(votes)
    assert order == [0, 1, 2]
