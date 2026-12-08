from itertools import product
from random import Random

import pytest

from simulator.allocator import split_layers, split_layers_fill


def brute_force(caps, per_layer, total, fixed_path, fixed_max, in_flight):
    best = None
    for layers in product(*(range(1, cap + 1) for cap in caps)):
        if sum(layers) != total:
            continue
        stage = max(n * c for n, c in zip(layers, per_layer))
        path = sum(n * c for n, c in zip(layers, per_layer)) + fixed_path
        value = max(stage, fixed_max, path / in_flight)
        best = value if best is None else min(best, value)
    return best


@pytest.mark.parametrize("seed", range(60))
def test_fill_split_is_optimal_for_its_objective(seed):
    rng = Random(seed)
    k = rng.randint(1, 4)
    caps = tuple(rng.randint(1, 7) for _ in range(k))
    per_layer = tuple(rng.uniform(.5, 3) for _ in range(k))
    total = rng.randint(k, sum(caps))
    fixed_path, fixed_max, in_flight = rng.uniform(0, 4), rng.uniform(0, 3), rng.randint(1, 8)
    layers = split_layers_fill(caps, per_layer, total, fixed_path, fixed_max, in_flight)
    assert sum(layers) == total and all(1 <= n <= c for n, c in zip(layers, caps))
    stage = max(n * c for n, c in zip(layers, per_layer))
    path = sum(n * c for n, c in zip(layers, per_layer)) + fixed_path
    assert max(stage, fixed_max, path / in_flight) == pytest.approx(
        brute_force(caps, per_layer, total, fixed_path, fixed_max, in_flight))


def test_fill_split_favors_fast_gpus_when_few_groups_are_in_flight():
    # With one group in flight the whole path is serial, so layers go to the fast GPU.
    assert split_layers_fill((10, 10), (1., 3.), 10, 0., 0., 1) == (9, 1)
    # With many groups in flight it reduces to balancing the busiest stage.
    many = split_layers_fill((10, 10), (1., 3.), 10, 0., 0., 64)
    assert max(n * c for n, c in zip(many, (1., 3.))) == pytest.approx(
        max(n * c for n, c in zip(split_layers((10, 10), (1., 3.), 10), (1., 3.))))


def test_fill_split_rejects_infeasible_capacity():
    assert split_layers_fill((2, 2), (1., 1.), 5, 0., 0., 2) is None
