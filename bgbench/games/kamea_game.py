"""Kamea 7×7. Player 0 is White. Board indices run from a7 to g1."""

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from bgbench.game import Game
from bgbench.match.view import MatchView, PromptStyle

TILES = "".join(
    ("bryyrbb", "ryyrbyb", "yyrbrbr", "yrbpbry", "rbrbryy", "bybryyr", "bbryyrb")
)
SQUARES = [f"{file}{rank}" for rank in range(7, 0, -1) for file in "abcdefg"]
PIECES = ("W", "B")
GOALS = (range(7), range(42, 49))
STRAIGHT = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIAGONAL = ((1, 1), (-1, -1), (1, -1), (-1, 1))
LEAP = ((1, 2), (1, -2), (-1, 2), (-1, -2), (2, 1), (2, -1), (-2, 1), (-2, -1))
DIRECTIONS = {"r": STRAIGHT, "b": DIAGONAL, "p": STRAIGHT + DIAGONAL, "y": LEAP}
PLY_LIMIT = 120


@dataclass
class KameaState:
    """A position includes the side to move and counts for threefold repetition."""

    board: str
    current_player: int = 0
    ply: int = 0
    repetitions: dict[str, int] = field(default_factory=dict)
    winner: int | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _last_stand(board: str, player: int) -> bool:
    return board.count(PIECES[player]) == 2 and board.count(PIECES[1 - player]) > 2


def _formation(board: str, player: int) -> bool:
    colors = {TILES[i] for i in GOALS[player] if board[i] == PIECES[player]}
    return len(colors) >= 2


def _moves(board: str, player: int) -> dict[str, tuple[int, int]]:
    """Map the same coordinate strings used in prompts to source and target indices."""
    moves = {}
    prism = _last_stand(board, player)
    for start, piece in enumerate(board):
        if piece != PIECES[player]:
            continue
        row, col = divmod(start, 7)
        tile = "p" if prism else TILES[start]
        reach = 1 if tile == "y" else 3
        for dr, dc in DIRECTIONS[tile]:
            for distance in range(1, reach + 1):
                r, c = row + dr * distance, col + dc * distance
                if not (0 <= r < 7 and 0 <= c < 7):
                    break
                end = 7 * r + c
                if board[end] == piece:
                    break
                moves[f"{SQUARES[start]}-{SQUARES[end]}"] = (start, end)
                if board[end] != ".":
                    break
    return moves


def _move_piece(board: str, start: int, end: int) -> str:
    pieces = list(board)
    pieces[start], pieces[end] = ".", pieces[start]
    return "".join(pieces)


def _result(state: KameaState) -> tuple[int | None, str | None]:
    """Adjudicate after a move, in the same order as the Kamea arena."""
    board, turn = state.board, state.current_player
    mover = 1 - turn
    if board.count(PIECES[turn]) <= 1:
        return mover, "capture"
    # If the player to move still has two colors, they survived the reply.
    if _formation(board, turn):
        return turn, "territory"
    replies = _moves(board, turn)
    if not replies:
        return mover, "stalemate"
    if state.repetitions[f"{turn}{board}"] >= 3:
        return None, "repetition"
    if _formation(board, mover):
        # Only a capture can break a formation. A quiet reply always loses.
        captures = ((a, b) for a, b in replies.values() if board[b] != ".")
        if all(_formation(_move_piece(board, a, b), mover) for a, b in captures):
            return mover, "territory"
    if state.ply >= PLY_LIMIT:
        return None, "move limit"
    return None, None


def _render(board: str) -> str:
    rows = ["  a  b  c  d  e  f  g"]
    for row in range(7):
        cells = [board[i] + TILES[i] for i in range(7 * row, 7 * row + 7)]
        rows.append(f"{7 - row} " + " ".join(cells))
    return "\n".join(rows)


class KameaGame(Game[KameaState, str]):
    """Two-player, deterministic strategy game with tile-dependent movement."""

    def get_initial_state(self) -> KameaState:
        board = "B" * 7 + "." * 35 + "W" * 7
        return KameaState(board, repetitions={"0" + board: 1})

    def get_rules_explanation(self) -> str:
        return (
            "Kamea. White (W) starts on rank 1 and moves first. Black (B) starts on rank 7. "
            "Each cell shows a piece or . for empty, then its permanent tile. "
            "Move one piece using its starting tile. Red r slides horizontally or vertically, "
            "blue b diagonally, prism p either way. Slide 1–3 squares without jumping. "
            "Gold y jumps two squares along one axis and one along the other, like a chess knight. "
            "Land on an empty cell or capture by landing on an enemy. "
            "In Last Stand, while you have exactly two pieces against three or more, "
            "both move as prisms. Printed colors still count for victory.\n"
            "Win by occupying two different tile colors on the enemy starting rank "
            "through one opponent reply. An unbreakable formation wins immediately. "
            "You also win by leaving the opponent with one piece or no legal move. "
            "Draw on the third occurrence of a position with the same side to move "
            f"or after {PLY_LIMIT} individual moves."
        )

    def get_move_format_instructions(self) -> str:
        return "Choose one legal move. Return only source-destination, e.g. a1-d4."

    def get_player_view(
        self,
        state: KameaState,
        player_id: int,
        history: list[dict[str, Any]] | None = None,
        prompt_style: PromptStyle = PromptStyle.HEADER,
    ) -> MatchView:
        moves: list[str] = []
        if not self.is_terminal(state) and player_id == state.current_player:
            moves = list(_moves(state.board, player_id))
        stand = [PIECES[p] for p in (0, 1) if _last_stand(state.board, p)]
        visible: dict[str, Any] = {
            "board": _render(state.board),
            "you": PIECES[player_id],
            "turn": PIECES[state.current_player],
            "ply": state.ply,
            "occurrences": state.repetitions.get(
                f"{state.current_player}{state.board}", 1
            ),
            "last_stand": ", ".join(stand) or "none",
            "legal_moves": " ".join(moves),
        }
        if state.reason:
            visible["result"] = (
                "Draw" if state.winner is None else f"{PIECES[state.winner]} wins"
            )
            visible["reason"] = state.reason
        return MatchView(
            visible_state=visible,
            valid_moves=moves,
            is_terminal=self.is_terminal(state),
            winner=state.winner,
            history=history or [],
            prompt_style=prompt_style,
            rules_explanation=self.get_rules_explanation(),
            move_format_instructions=self.get_move_format_instructions(),
        )

    def parse_move(self, move_str: str) -> str | None:
        """Accept a single coordinate pair, with optional hyphen and spaces."""
        match = re.fullmatch(
            r"([a-g][1-7])\s*-?\s*([a-g][1-7])", move_str.strip().lower()
        )
        return "-".join(match.groups()) if match else None

    def validate_move(
        self, state: KameaState, player_id: int, move: str
    ) -> tuple[bool, str]:
        if self.is_terminal(state):
            return False, "The game is over."
        if player_id != state.current_player:
            return False, "It is the other player's turn."
        if move not in _moves(state.board, player_id):
            return False, "Illegal move. Choose a listed source-destination pair."
        return True, ""

    def apply_move(self, state: KameaState, player_id: int, move: str) -> KameaState:
        valid, error = self.validate_move(state, player_id, move)
        if not valid:
            raise ValueError(error)
        board = _move_piece(
            state.board, SQUARES.index(move[:2]), SQUARES.index(move[-2:])
        )
        turn = 1 - player_id
        key = f"{turn}{board}"
        counts = state.repetitions.copy()
        counts[key] = counts.get(key, 0) + 1
        result = KameaState(board, turn, state.ply + 1, counts)
        result.winner, result.reason = _result(result)
        return result

    def get_current_player(self, state: KameaState) -> int:
        return state.current_player

    def get_next_state(self, state: KameaState, move: str) -> KameaState:
        return self.apply_move(state, state.current_player, move)

    def is_terminal(self, state: KameaState) -> bool:
        return state.reason is not None

    def get_winner(self, state: KameaState) -> int | None:
        return state.winner

    def serialize_state(self, state: KameaState) -> dict[str, Any]:
        return state.to_dict()

    def deserialize_state(self, state_data: dict[str, Any]) -> KameaState:
        return KameaState(**state_data)
