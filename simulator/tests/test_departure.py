import pytest

from simulator.allocator import PlacementProblem, dp_lookup, dynamic_program, heuristic
from simulator.config import Allocation
from simulator.experiments._validation_fixture import MODEL, fabric
from simulator.recovery import STRATEGIES, patches, recover, reload_seconds
from simulator.simulator import Departure, simulate_stream
from simulator.workloads import Request

AVAILABLE = frozenset({"g0", "g1", "g2", "g8", "g9"})


def requests(n=16, output=3):
    return tuple(Request(i, .002 * i, 1, output) for i in range(n))


def problem():
    topology = fabric(access_bps=20_000, uplink_bps=10_000, available=AVAILABLE)
    return PlacementProblem(topology, MODEL, [(1, 3)], 8, fill_aware=True)


def test_departure_outside_pipeline_changes_nothing():
    p = problem()
    placement = Allocation(("g0", "g1"), (2, 2))
    base = simulate_stream(placement, p.topology, MODEL, requests())
    other = simulate_stream(placement, p.topology, MODEL, requests(),
                            departure=Departure(.01, "g9", Allocation(("g8", "g2"), (2, 2)), 1.))
    assert other.metrics.makespan_seconds == base.metrics.makespan_seconds
    assert other.restarted_requests == 0 and other.recovered_at is None


def test_departure_restarts_active_requests_on_replacement():
    p = problem()
    placement = Allocation(("g0", "g1"), (2, 2))
    base = simulate_stream(placement, p.topology, MODEL, requests())
    run = simulate_stream(placement, p.topology, MODEL, requests(),
                          departure=Departure(.05, "g1", Allocation(("g0", "g2"), (2, 2)), .5))
    assert run.restarted_requests > 0
    assert run.recovered_at == pytest.approx(.55)
    assert len(run.completion) == len(requests())
    assert run.metrics.makespan_seconds > base.metrics.makespan_seconds + .5
    # Nothing is admitted while the replacement loads.
    assert not any(.05 < t < .55 for t in run.admission.values())


def test_departure_rejects_replacement_using_departed_gpu():
    p = problem()
    placement = Allocation(("g0", "g1"), (2, 2))
    with pytest.raises(ValueError):
        simulate_stream(placement, p.topology, MODEL, requests(),
                        departure=Departure(.05, "g1", placement, .5))


@pytest.mark.parametrize("departed", sorted(AVAILABLE))
def test_dp_lookup_matches_rerunning_dp(departed):
    p = problem()
    table = {}
    dynamic_program(p, table=table)
    reduced = p.without(departed)
    rerun = dynamic_program(reduced)
    looked_up = dp_lookup(reduced, table)
    assert departed not in looked_up.allocation.gpu_ids
    assert reduced.score(looked_up.allocation) == pytest.approx(reduced.score(rerun.allocation))


def test_warm_start_avoids_departed_gpu():
    p = problem()
    reduced = p.without("g1")
    search = heuristic(reduced, warm_start=("g0", "g1"))
    assert search.allocation is not None and "g1" not in search.allocation.gpu_ids


def test_reload_keeps_held_layers_and_rebuild_loads_all():
    p = problem()
    old = Allocation(("g0", "g1"), (2, 2))
    same_layers = Allocation(("g0", "g2"), (2, 2))
    seconds, loaded, _ = reload_seconds(p, old, same_layers, "g1", storage_bps=1_000)
    assert loaded == 2 and seconds > 0
    _, everything, peers = reload_seconds(p, old, same_layers, "g1", storage_bps=1_000, reuse=False)
    assert everything == 4 and peers == 0


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_strategy_returns_a_replacement(strategy):
    p = problem()
    table = {}
    dynamic_program(p, table=table)
    current = Allocation(("g0", "g1"), (2, 2))
    result = recover(p, current, "g1", strategy, storage_bps=1_000, table=table, remaining=10)
    assert result.allocation is not None and "g1" not in result.allocation.gpu_ids
    assert result.delay == pytest.approx(result.search_s + result.reload_s)


def test_patches_keep_surviving_stages():
    p = problem().without("g1")
    current = Allocation(("g0", "g1"), (1, 3))
    found = list(patches(p, current, "g1"))
    assert found and all(a.gpu_ids[0] == "g0" and a.layer_counts[0] == 1 for a in found)
    assert all("g1" not in a.gpu_ids and sum(a.layer_counts) == 4 for a in found)
    assert max(len(a.gpu_ids) for a in found) == 4


def test_reload_aware_spreads_the_reload_when_little_work_remains():
    p = problem()
    current = Allocation(("g0", "g1"), (1, 3))
    soon = recover(p, current, "g1", "reload_aware", storage_bps=1, remaining=0)
    single = Allocation(("g0", "g2"), (1, 3))
    assert soon.reload_s < reload_seconds(p, current, single, "g1", storage_bps=1)[0]
