from dataclasses import dataclass

from complexity_model.beatmap import Note

DOT = 8
VECTORS = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0), 4: (-1, 1), 5: (1, 1), 6: (-1, -1), 7: (1, -1)}
SAME_TIME = 1e-3
UPWARD = {0, 4, 5}
DIAGONAL = {4, 5, 6, 7}
BOTTOM_ROW = 0
TOP_ROW = 2
OUTER_COLUMNS = {0, 3}
OWN_SIDE = {0: {0, 1}, 1: {2, 3}}


@dataclass(frozen=True)
class SwingShares:
    reset_share: float
    dot_share: float
    bottom_up_share: float
    crossover_share: float
    top_row_share: float
    diagonal_share: float
    vertical_stack_share: float
    outer_share: float
    pairs: int


def swing_shares(notes: list[Note]) -> SwingShares:
    by_color: dict[int, list[Note]] = {0: [], 1: []}
    for note in notes:
        if note.color in by_color:
            by_color[note.color].append(note)
    total = sum(len(v) for v in by_color.values())
    if total == 0:
        return SwingShares(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    dots = sum(1 for v in by_color.values() for n in v if n.direction == DOT)
    bottom_ups = sum(
        1 for v in by_color.values() for n in v if n.y == BOTTOM_ROW and n.direction in UPWARD
    )
    everything = [n for v in by_color.values() for n in v]
    crossovers = sum(1 for n in everything if n.x not in OWN_SIDE[n.color])
    top_rows = sum(1 for n in everything if n.y == TOP_ROW)
    diagonals = sum(1 for n in everything if n.direction in DIAGONAL)
    outers = sum(1 for n in everything if n.x in OUTER_COLUMNS)
    pairs = 0
    resets = 0
    vertical_stacks = 0
    for hand in by_color.values():
        hand.sort(key=lambda n: n.seconds)
        for a, b in zip(hand, hand[1:]):
            if b.seconds - a.seconds < SAME_TIME:
                if a.x == b.x and a.y != b.y:
                    vertical_stacks += 2
                continue
            pairs += 1
            if a.direction == DOT or b.direction == DOT or _dot(a.direction, b.direction) > 0:
                resets += 1
    return SwingShares(resets / pairs if pairs else 0.0, dots / total, bottom_ups / total, crossovers / total,
                       top_rows / total, diagonals / total, vertical_stacks / total, outers / total, pairs)


def _dot(first: int, second: int) -> int:
    a, b = VECTORS[first], VECTORS[second]
    return a[0] * b[0] + a[1] * b[1]
