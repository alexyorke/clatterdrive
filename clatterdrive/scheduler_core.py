from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Final


@dataclass(frozen=True)
class SchedulerRequest:
    id: str
    lba: int
    size: int
    is_write: bool
    op_kind: str
    sync: bool
    arrival_time: float
    deadline: float
    extent_count: int = 0
    directory_entry_count: int = 0
    fragmentation_score: int = 0


REQUEST_ID_PREFIX: Final[str] = "req-"


def next_request_id(sequence: int) -> tuple[str, int]:
    return f"{REQUEST_ID_PREFIX}{sequence}", sequence + 1


def build_request(
    *,
    sequence: int,
    lba: int,
    size: int,
    is_write: bool,
    op_kind: str,
    sync: bool,
    arrival_time: float,
    read_deadline_s: float,
    write_deadline_s: float,
    extent_count: int = 0,
    directory_entry_count: int = 0,
    fragmentation_score: int = 0,
) -> tuple[SchedulerRequest, int]:
    request_id, next_sequence = next_request_id(sequence)
    deadline = arrival_time + (write_deadline_s if is_write else read_deadline_s)
    return (
        SchedulerRequest(
            id=request_id,
            lba=lba,
            size=size,
            is_write=is_write,
            op_kind=op_kind,
            sync=sync,
            arrival_time=arrival_time,
            deadline=deadline,
            extent_count=max(0, int(extent_count)),
            directory_entry_count=max(0, int(directory_entry_count)),
            fragmentation_score=max(0, int(fragmentation_score)),
        ),
        next_sequence,
    )


def size_in_blocks(size_bytes: int, block_bytes: int) -> int:
    return max(1, -(-size_bytes // block_bytes))


def can_submit(outstanding: int, max_queue_depth: int) -> bool:
    return outstanding < max_queue_depth


def outstanding_after_submit(outstanding: int) -> int:
    return outstanding + 1


def outstanding_after_completion(outstanding: int, follower_count: int) -> int:
    return max(0, outstanding - 1 - follower_count)


def completion_ids(root_id: str, followers: tuple[str, ...]) -> tuple[str, ...]:
    return (root_id, *followers)


def _barrier(request: SchedulerRequest) -> bool:
    # Treat the simulator's synchronous API as an ordered boundary.
    return request.sync or request.op_kind == "flush"


def _conflict(first: SchedulerRequest, second: SchedulerRequest, block_bytes: int) -> bool:
    if not (first.is_write or second.is_write):
        return False
    return (first.lba < second.lba + size_in_blocks(second.size, block_bytes)
            and second.lba < first.lba + size_in_blocks(first.size, block_bytes))


def dispatchable_tags(
    queue: tuple[SchedulerRequest, ...], *, block_bytes: int, ncq_depth: int,
) -> tuple[SchedulerRequest, ...]:
    """Expose only device-resident tags whose predecessors have completed."""
    ready: list[SchedulerRequest] = []
    for index, request in enumerate(queue[:max(1, min(32, ncq_depth))]):
        if _barrier(request):
            return (request,) if index == 0 else tuple(ready)
        if not any(_conflict(prior, request, block_bytes) for prior in queue[:index]):
            ready.append(request)
    return tuple(ready)


def merge_request(
    queue: tuple[SchedulerRequest, ...],
    incoming: SchedulerRequest,
    *,
    block_bytes: int,
) -> tuple[tuple[SchedulerRequest, ...], str | None]:
    updated_queue = list(queue)
    for index, request in enumerate(updated_queue):
        if _barrier(incoming) or any(
            _barrier(middle) or _conflict(middle, incoming, block_bytes)
            for middle in queue[index + 1:]
        ):
            continue
        if request.is_write != incoming.is_write or request.op_kind != incoming.op_kind or request.sync != incoming.sync:
            continue
        # Requests begin at block boundaries. Summing two partial-block byte
        # counts would erase the gap and undercount the physical sectors.
        if request.size % block_bytes or incoming.size % block_bytes:
            continue

        request_blocks = size_in_blocks(request.size, block_bytes)
        incoming_blocks = size_in_blocks(incoming.size, block_bytes)
        back_merge = request.lba + request_blocks == incoming.lba
        front_merge = incoming.lba + incoming_blocks == request.lba
        if back_merge or front_merge:
            updated_queue[index] = replace(
                request,
                lba=incoming.lba if front_merge else request.lba,
                size=request.size + incoming.size,
                deadline=min(request.deadline, incoming.deadline),
                extent_count=request.extent_count + incoming.extent_count,
                directory_entry_count=max(request.directory_entry_count, incoming.directory_entry_count),
                fragmentation_score=max(request.fragmentation_score, incoming.fragmentation_score),
            )
            return tuple(updated_queue), request.id
    return (*queue, incoming), None


def pick_next_request(
    queue: tuple[SchedulerRequest, ...],
    *,
    current_lba: int,
    direction: int,
    now: float,
    positioning_costs: Mapping[str, float] | None = None,
) -> tuple[tuple[SchedulerRequest, ...], SchedulerRequest | None, int]:
    if not queue:
        return queue, None, direction

    expired = [request for request in queue if request.deadline <= now]
    if expired:
        request = min(expired, key=lambda item: (item.deadline, item.arrival_time))
        remaining = tuple(item for item in queue if item.id != request.id)
        return remaining, request, direction

    if positioning_costs:
        request = min(
            queue,
            key=lambda item: (
                positioning_costs.get(item.id, float("inf")),
                item.deadline,
                item.arrival_time,
            ),
        )
        remaining = tuple(item for item in queue if item.id != request.id)
        next_direction = 1 if request.lba >= current_lba else -1
        return remaining, request, next_direction

    forward = [request for request in queue if request.lba >= current_lba]
    backward = [request for request in queue if request.lba < current_lba]

    if direction >= 0 and forward:
        request = min(forward, key=lambda item: item.lba)
        remaining = tuple(item for item in queue if item.id != request.id)
        return remaining, request, direction
    if direction < 0 and backward:
        request = max(backward, key=lambda item: item.lba)
        remaining = tuple(item for item in queue if item.id != request.id)
        return remaining, request, direction

    return pick_next_request(
        queue,
        current_lba=current_lba,
        direction=-direction,
        now=now,
        positioning_costs=positioning_costs,
    )
