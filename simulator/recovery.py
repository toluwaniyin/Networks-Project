"""Replacement placements and weight reload time after a GPU leaves."""

from dataclasses import dataclass
from itertools import permutations
from time import perf_counter

from .allocator import PlacementProblem, Search, dp_lookup, dynamic_program, heuristic, split_layers
from .config import Allocation
from .costs import weight_bytes

STRATEGIES = ("repair", "resolve", "dp", "dp_table", "rebuild", "reload_aware")


@dataclass(frozen=True)
class Recovery:
    allocation: Allocation | None
    search_s: float
    reload_s: float
    layers_loaded: int
    layers_from_peers: int

    @property
    def delay(self) -> float:
        return self.search_s + self.reload_s


def _ranges(allocation: Allocation) -> dict[str, range]:
    held, first = {}, 0
    for gpu, n in zip(allocation.gpu_ids, allocation.layer_counts):
        held[gpu] = range(first, first + n)
        first += n
    return held


def reload_seconds(problem: PlacementProblem, old: Allocation, new: Allocation, departed: str,
                   *, storage_bps: float, reuse: bool = True) -> tuple[float, int, int]:
    """Time until every GPU in ``new`` holds its layers.

    A GPU keeps layers it already held. Each missing layer comes from storage
    at ``storage_bps`` or, if faster, from a surviving GPU that held it, over
    the residual bandwidth of their route. GPUs load in parallel; transfers
    into one GPU are sequential and contention between them is ignored.
    Returns (seconds, layers loaded, layers copied from peers).
    """
    layer_bits = 8 * weight_bytes(problem.model, 1)
    before = {g: r for g, r in _ranges(old).items() if g != departed} if reuse else {}
    holder = {layer: g for g, r in before.items() for layer in r}
    slowest = loaded = from_peers = 0
    for gpu, layers in _ranges(new).items():
        seconds = 0.
        for layer in layers:
            if layer in before.get(gpu, ()):
                continue
            loaded += 1
            best = layer_bits / storage_bps
            source = holder.get(layer)
            if source is not None:
                link = problem.topology.link(source, gpu)
                peer = link.latency_seconds + layer_bits / link.bandwidth_bits_per_second
                if peer < best:
                    best = peer
                    from_peers += 1
            seconds += best
        slowest = max(slowest, seconds)
    return slowest, loaded, from_peers


def patches(problem: PlacementProblem, current: Allocation, departed: str, *,
            width: int = 8, most: int = 3):
    """Keep surviving stages in place and split the departed stage across new GPUs.

    New GPUs come from the ``width`` fastest unused ones, up to ``most`` of
    them in any order. More GPUs load the lost layers in parallel.
    """
    i = current.gpu_ids.index(departed)
    lost = current.layer_counts[i]
    unused = sorted((g for g in problem.ids if g not in current.gpu_ids),
                    key=lambda g: (problem.compute[g], -problem.capacities[g], g))[:width]
    for k in range(1, most + 1):
        for chain in permutations(unused, k):
            layers = split_layers(tuple(problem.capacities[g] for g in chain),
                                  tuple(problem.compute[g] for g in chain), lost)
            if layers is not None:
                yield Allocation((*current.gpu_ids[:i], *chain, *current.gpu_ids[i + 1:]),
                                 (*current.layer_counts[:i], *layers, *current.layer_counts[i + 1:]))


def recover(problem: PlacementProblem, current: Allocation, departed: str, strategy: str, *,
            storage_bps: float, table: dict | None = None, budget: int = 768,
            timeout: float = 2, remaining: int | None = None) -> Recovery:
    """Find a replacement for ``current`` without ``departed`` and price its reload.

    ``repair`` warm-starts the heuristic from the current order, ``resolve``
    reruns it from scratch, ``dp`` reruns DP, and ``dp_table`` looks up a
    table recorded by DP on the full pool. ``rebuild`` reruns the heuristic
    and reloads every layer from storage. ``reload_aware`` takes the repair,
    resolve and patched candidates and minimizes reload time plus
    ``remaining`` requests at the candidate's score.
    """
    reduced = problem.without(departed)
    start = perf_counter()
    if strategy == "repair":
        search = heuristic(reduced, budget=budget, physical=True, warm_start=current.gpu_ids)
    elif strategy in ("resolve", "rebuild"):
        search = heuristic(reduced, budget=budget, physical=True)
    elif strategy == "dp":
        search = dynamic_program(reduced, timeout=timeout)
    elif strategy == "reload_aware":
        if remaining is None:
            raise ValueError("reload_aware needs the number of remaining requests")
        found = {heuristic(reduced, budget=budget, physical=True, warm_start=current.gpu_ids).allocation,
                 heuristic(reduced, budget=budget, physical=True).allocation,
                 *patches(reduced, current, departed)} - {None}

        def finish(allocation):
            reload, _, _ = reload_seconds(problem, current, allocation, departed,
                                          storage_bps=storage_bps)
            return reload + remaining * reduced.score(allocation, physical=True)

        best = min(found, key=finish, default=None)
        search = Search(best, len(found), "complete" if best else "infeasible", 0.)
    elif strategy == "dp_table":
        if table is None:
            raise ValueError("dp_table needs a table recorded by dynamic_program")
        search = dp_lookup(reduced, table)
    else:
        raise ValueError(f"Unknown strategy {strategy}")
    search_s = perf_counter() - start
    if search.allocation is None:
        return Recovery(None, search_s, 0., 0, 0)
    seconds, loaded, from_peers = reload_seconds(problem, current, search.allocation, departed,
                                                 storage_bps=storage_bps,
                                                 reuse=strategy != "rebuild")
    return Recovery(search.allocation, search_s, seconds, loaded, from_peers)
