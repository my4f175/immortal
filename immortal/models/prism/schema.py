"""Exact Epsilon-Prism v2 TENHOU_4P input schema, column namespaces, and tile relations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch

# Coding constants matching FieldSpec.Coding
FLAG = "FLAG"
COUNT = "COUNT"
ID = "ID"
ENUM = "ENUM"

# Exact TENHOU_4P field layouts (name, coding, vocab_size, repeats) in exact enum declaration order.
ROUND_FIELDS: List[Tuple[str, str, int, int]] = [
    ("DECISION_KIND",      ENUM,  5,  1),  # TURN, RESPONSE, CHANKAN, POST_CALL_DAHAI
    ("ROUND_WIND",         ENUM,  5,  1),  # E, S, W, N
    ("KYOKU",              ID,    13, 1),  # 0..11 (+1)
    ("HONBA",              COUNT, 17, 1),  # 0..16
    ("KYOTAKU",            COUNT, 17, 1),  # 0..16
    ("DRAWS_LEFT",         COUNT, 19, 1),  # 0..18
    ("KANS",               COUNT, 5,  1),  # 0..4
    ("LAST_LIVE_TILE",     FLAG,  2,  1),
    ("FIRST_CYCLE",        FLAG,  2,  1),
    ("CALL_MADE",          FLAG,  2,  1),
    ("WEST_POSSIBLE",      FLAG,  2,  1),
    ("FURITEN_DISCARD",    FLAG,  2,  1),
    ("FURITEN_TEMPORARY",  FLAG,  2,  1),
    ("FURITEN_RIICHI",     FLAG,  2,  1),
    ("LAST_EVENT",         ENUM,  4,  1),  # DRAW, DISCARD, KAN_ATTEMPT
    ("LAST_EVENT_SEAT",    ID,    5,  1),  # 0..3 (+1)
    ("LAST_EVENT_TILE",    ID,    35, 1),  # 0..33 (+1)
    ("LAST_EVENT_AKA",     FLAG,  2,  1),
    ("LAST_EVENT_RINSHAN", FLAG,  2,  1),
    ("LAST_KAN_KIND",      ENUM,  4,  1),  # ANKAN, KAKAN, DAIMINKAN
    ("DEFERRED_DORA",      FLAG,  2,  1),
]

SEAT_FIELDS: List[Tuple[str, str, int, int]] = [
    ("RELATIVE_SEAT",        ID,    5,  1),
    ("WIND",                 ENUM,  5,  1),
    ("RANK",                 ID,    5,  1),
    ("RIICHI",               ENUM,  4,  1),  # NONE, RIICHI, DOUBLE_RIICHI
    ("IPPATSU",              FLAG,  2,  1),
    ("MENZEN",               FLAG,  2,  1),
    ("BEFORE_FIRST_DISCARD", FLAG,  2,  1),
    ("MELDS",                COUNT, 5,  1),
    ("KANS",                 COUNT, 5,  1),
    # NUKI omitted in TENHOU_4P
    ("DISCARDS",             COUNT, 87, 1),
    ("OPEN_YAKUHAI_HAN",     COUNT, 6,  1),
    ("OPEN_SUIT",            ENUM,  5,  1),  # FIRST, SECOND, THIRD, HONORS
    ("OPEN_TANYAO",          FLAG,  2,  1),
    ("OPEN_TRIPLETS",        FLAG,  2,  1),
    ("OPEN_DORA",            COUNT, 24, 1),
    ("NAGASHI",              FLAG,  2,  1),
    ("PASS_BY_DIRECT_RON",   ENUM,  15, 1),
    ("PASS_BY_OTHER_RON",    ENUM,  15, 1),
    ("PASS_BY_TSUMO",        ENUM,  15, 1),
    ("PASSED_BY_RON",        ENUM,  15, 1),
    ("PASSED_BY_TSUMO",      ENUM,  15, 1),
]

TILE_FIELDS: List[Tuple[str, str, int, int]] = [
    ("TILE",           ID,    35, 1),
    ("HAND",           COUNT, 5,  1),
    ("HAND_AKA",       FLAG,  2,  1),
    ("DRAWN",          FLAG,  2,  1),
    ("VISIBLE",        COUNT, 5,  1),
    ("UNSEEN",         COUNT, 5,  1),
    ("DORA",           COUNT, 5,  1),
    ("UNSEEN_AKA",     FLAG,  2,  1),
    ("OWN_RIVER",      FLAG,  2,  1),
    ("SAFETY",         ENUM,  4,  3),  # 3 opponents: GENBUTSU, PASSED_AFTER_RIICHI, PASSED_THIS_CYCLE
    ("YAKUHAI",        COUNT, 3,  4),  # 4 seats: 0..2
    ("CURRENT_WAIT",   FLAG,  2,  1),
    ("CURRENT_UKEIRE", FLAG,  2,  1),
]

EVENT_FIELDS: List[Tuple[str, str, int, int]] = [
    ("KIND",               ENUM, 8,  1),  # DISCARD, CHI, PON, DAIMINKAN, ANKAN, KAKAN, DORA_INDICATOR
    ("AUTHOR",             ID,   5,  1),
    ("TILE",               ID,   35, 1),
    ("AKA",                FLAG, 2,  1),
    ("TSUMOGIRI",          FLAG, 2,  1),
    ("RIICHI_DECLARATION", FLAG, 2,  1),
    ("CALLED_BY",          ID,   5,  1),
    ("CALLED_TILE",        ID,   35, 1),
    ("SOURCE",             ID,   5,  1),
    ("AKA_SOURCE",         ENUM, 5,  1),  # NONE, CALLED_TILE, CONSUMED_HAND_TILE, ADDED_KAN_TILE
    ("DISCARD_INDEX",      ID,   87, 1),
    ("AUTHOR_IN_RIICHI",   FLAG, 2,  1),
]

TRANSITION_FIELDS: List[Tuple[str, str, int, int]] = [
    ("ACTION",           ENUM,  12, 1),  # DAHAI..KYUSHU_KYUHAI (11 values)
    ("MAIN_TILE",        ID,    35, 1),
    ("TILE_SELECTION",   ENUM,  6,  1),  # NOT_APPLICABLE, NON_AKA, AKA, TSUMOGIRI, TSUMOGIRI_AKA
    ("CALL_DISCARD",     ID,    35, 1),
    ("CALL_DISCARD_AKA", FLAG,  2,  1),
    ("MENZEN",           FLAG,  2,  1),
    ("SHANTEN",          ID,    8,  1),
    ("STANDARD_SHANTEN", ID,    10, 1),
    ("CHIITOI_SHANTEN",  ID,    8,  1),
    ("KOKUSHI_SHANTEN",  ID,    15, 1),
    ("UKEIRE_KINDS",     COUNT, 35, 1),
    ("WAIT_KINDS",       COUNT, 14, 1),
    ("FURITEN",          ENUM,  4,  1),  # DISCARD, TEMPORARY, RIICHI_PERSISTENT
    ("DORA",             COUNT, 24, 1),
    ("WIN_HAN",          COUNT, 14, 1),
    ("WIN_FU",           COUNT, 12, 1),
    ("WIN_YAKUMAN",      COUNT, 13, 1),
    ("URA_INDICATORS",   COUNT, 6,  1),
]

# Relation attribute columns (per token):
#   0: TILE (0 or tile+1)
#   1: OWNER (0 or rel_seat+1)
#   2: EVENT (round: public_events; event: pos+1? Wait: let's check c.id(0, publicEvents) -> +1!)
#   3: OWNER_RIICHI_EVENT
#   4: OWNER_LAST_DISCARD_EVENT
#   5: LINK
#   6..8: SAFETY[0..2] (for opponents 1..3)
REL_WIDTH = 9
REL_COL_TILE = 0
REL_COL_OWNER = 1
REL_COL_EVENT = 2
REL_COL_RIICHI = 3
REL_COL_LAST_DISCARD = 4
REL_COL_LINK = 5
REL_COL_SAFETY = 6

# ActionRole indices for TENHOU_4P (excluding NUKI):
#   0: DISCARD (no gate)
#   1: RIICHI  (gate 0)
#   2: CALL    (gate 1)
#   3: KAN     (gate 2)
#   4: TSUMO   (gate 3)
#   5: RON     (gate 4)
#   6: KYUSHU  (gate 5)
#   7: PASS    (no gate)
ROLE_DISCARD = 0
ROLE_RIICHI  = 1
ROLE_CALL    = 2
ROLE_KAN     = 3
ROLE_TSUMO   = 4
ROLE_RON     = 5
ROLE_KYUSHU  = 6
ROLE_PASS    = 7


@dataclass(frozen=True)
class FieldLayout:
    width: int
    table_rows: int
    embedded_cols: Tuple[int, ...]
    embedded_offsets: Tuple[int, ...]
    flag_cols: Tuple[int, ...]

    def input_width(self, dim: int, num_scalars: int) -> int:
        return len(self.embedded_cols) * dim + len(self.flag_cols) + num_scalars


def build_layout(fields: List[Tuple[str, str, int, int]]) -> FieldLayout:
    col = 0
    off = 0
    emb_cols: List[int] = []
    emb_offs: List[int] = []
    flg_cols: List[int] = []
    for _name, coding, vocab, repeats in fields:
        for _ in range(repeats):
            if coding == FLAG:
                flg_cols.append(col)
            else:
                emb_cols.append(col)
                emb_offs.append(off)
            col += 1
            off += vocab
    return FieldLayout(
        width=col,
        table_rows=off,
        embedded_cols=tuple(emb_cols),
        embedded_offsets=tuple(emb_offs),
        flag_cols=tuple(flg_cols),
    )


ROUND_LAYOUT = build_layout(ROUND_FIELDS)
SEAT_LAYOUT = build_layout(SEAT_FIELDS)
TILE_LAYOUT = build_layout(TILE_FIELDS)
EVENT_LAYOUT = build_layout(EVENT_FIELDS)
TRANSITION_LAYOUT = build_layout(TRANSITION_FIELDS)

# Verify exact parity with epsilon-prism-v760!
assert ROUND_LAYOUT.table_rows == 149 and ROUND_LAYOUT.input_width(16, 1) == 187
assert SEAT_LAYOUT.table_rows == 238 and SEAT_LAYOUT.input_width(16, 2) == 248
assert TILE_LAYOUT.table_rows == 91 and TILE_LAYOUT.input_width(8, 0) == 102
assert EVENT_LAYOUT.table_rows == 193 and EVENT_LAYOUT.input_width(8, 1) == 69
assert TRANSITION_LAYOUT.table_rows == 255 and TRANSITION_LAYOUT.input_width(8, 6 + 8) == 144

FIXED_TOKENS = 1 + 4 + 34  # 39
KEY_CODES = 1 + 4 * 2 + (5 * 2 * 5 * 2)  # 109


def build_tile_relation_table() -> torch.Tensor:
    """Return [34, 34] int64 table matching MahjongTileRelation.between(query, key).ordinal()."""
    tbl = torch.zeros((34, 34), dtype=torch.long)
    for q in range(34):
        qg = q // 9 if q < 27 else (3 if q < 31 else 4)
        for k in range(34):
            kg = k // 9 if k < 27 else (3 if k < 31 else 4)
            if q == k:
                rel = 0  # SELF
            elif qg < 3 and kg < 3:
                if qg == kg:
                    d = (k % 9) - (q % 9)
                    rel = (d + 9) if d < 0 else (d + 8)  # -8.. -1 -> 1..8; +1..+8 -> 9..16
                else:
                    rel = 17 if (q % 9 == k % 9) else 18  # CROSS_SUIT_SAME_RANK / OTHER
            elif qg < 3 or kg < 3:
                rel = 22  # NUMBER_HONOR
            elif qg == kg:
                rel = 19 if qg == 3 else 20  # WIND_PAIR / DRAGON_PAIR
            else:
                rel = 21  # WIND_DRAGON
            tbl[q, k] = rel
    return tbl
