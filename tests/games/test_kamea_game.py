"""Rule, prompt, persistence and offline match tests for Kamea."""

import json
from dataclasses import replace
from unittest.mock import patch

import pytest
from sqlalchemy.orm import Session

from bgbench.data.models import Experiment, GameMatch, Player
from bgbench.games import AVAILABLE_GAMES
from bgbench.games.kamea_game import KameaGame, KameaState
from bgbench.llm.player import LLMPlayer
from bgbench.match.runner import MatchRunner
from bgbench.match.state_manager import MatchStateManager
from bgbench.match.view import PromptStyle

game = AVAILABLE_GAMES["kamea"]()


def position(white: str, black: str) -> KameaState:
    board = ["."] * 49
    for pieces, color in [(white, "W"), (black, "B")]:
        for file, rank in pieces.split():
            board[(7 - int(rank)) * 7 + "abcdefg".index(file)] = color
    return KameaState(board="".join(board))


@pytest.mark.parametrize("style", list(PromptStyle))
def test_opening_prompt(style: PromptStyle) -> None:
    state = game.get_initial_state()
    view = game.get_player_view(state, 0, prompt_style=style)
    assert len(view.valid_moves) == 24
    assert {"a1-d4", "c1-c4", "e1-g2"} <= set(view.valid_moves)
    prompt = json.dumps(view.format_prompt())
    assert "Last Stand" in prompt and ".p" in prompt
    assert view.prompt_style == style
    assert all(move in prompt for move in view.valid_moves)
    assert not game.get_player_view(state, 1).valid_moves


def test_move_validation_and_immutability() -> None:
    state = game.get_initial_state()
    before = game.serialize_state(state)
    assert game.parse_move(" A1-D4\n") == "a1-d4"
    for text in ["", "a0-a1", "h1-g2", "a1-d4 c1-c3", "maybe a1-d4"]:
        assert game.parse_move(text) is None
    for side, move in [(1, "a7-d4"), (0, "a1-b1"), (0, "a1-e5"), (0, "a7-d4")]:
        assert not game.validate_move(state, side, move)[0]
        with pytest.raises(ValueError):
            game.apply_move(state, side, move)
    after = game.apply_move(state, 0, "a1-d4")
    assert game.serialize_state(state) == before
    assert game.get_current_player(after) == 1
    captured = game.get_next_state(after, "a7-d4")
    assert captured.board[24] == "B" and captured.board.count("W") == 6
    assert after.board[24] == "W"


def test_slide_stops_at_first_piece_and_leap_jumps() -> None:
    state = position("d4 d3 c4 e4 d1 d2", "d6 f4 b3")
    moves = game.get_player_view(state, 0).valid_moves
    assert {"d4-d6", "d4-a7", "d1-b2"} <= set(moves)
    assert not {"d4-d7", "d4-c4", "d4-f4", "d4-d2"} & set(moves)


def test_landing_tile_changes_power() -> None:
    state = game.get_initial_state()
    state = game.get_next_state(state, "a1-d4")
    state = game.get_next_state(state, "b7-b6")
    moves = game.get_player_view(state, 0).valid_moves
    assert {"d4-d7", "d4-b6", "d4-g4"} <= set(moves)
    assert "d4-a7" not in moves  # b6 blocks the diagonal.


def test_last_stand_changes_movement_then_expires() -> None:
    state = position("d1 a1", "d3 g7 b7")
    moves = game.get_player_view(state, 0).valid_moves
    assert "d1-d3" in moves and "d1-c3" not in moves
    state = game.get_next_state(state, "d1-d3")
    state = game.get_next_state(state, "b7-b6")
    moves = game.get_player_view(state, 0).valid_moves
    assert "a1-b2" in moves and "a1-a2" not in moves


def test_back_row_must_survive_a_reply() -> None:
    attack = game.get_next_state(position("a7 b4", "a6 g7"), "b4-b7")
    assert not game.is_terminal(attack)
    assert game.get_winner(game.get_next_state(attack, "a6-a7")) == 1
    # With a third White piece, the same defense only breaks the hold.
    attack = game.get_next_state(position("a7 b4 c1", "a6 g7 f7"), "b4-b7")
    assert not game.is_terminal(game.get_next_state(attack, "a6-a7"))
    held = game.get_next_state(attack, "a6-a5")
    assert game.get_winner(held) == 0
    assert game.is_terminal(held)
    assert not game.get_player_view(held, 0).valid_moves
    with pytest.raises(ValueError):
        game.get_next_state(held, "a7-b6")


def test_unstoppable_win_uses_printed_colors_even_in_last_stand() -> None:
    won = game.get_next_state(position("a7 b4", "g7 g6 g5"), "b4-b7")
    assert game.get_winner(won) == 0
    same = game.get_next_state(position("a7 f4", "g7 g6 g5"), "f4-f7")
    assert not game.is_terminal(same)


def test_repetition_survives_json_resume() -> None:
    cycle = ["f1-f4", "b7-b4", "f4-f1", "b4-b7"]
    state = game.get_initial_state()
    for move in cycle:
        state = game.get_next_state(state, move)
    assert not game.is_terminal(state)
    state = KameaGame().deserialize_state(
        json.loads(json.dumps(game.serialize_state(state)))
    )
    for move in cycle:
        state = game.get_next_state(state, move)
    assert game.is_terminal(state) and game.get_winner(state) is None
    assert state.reason == "repetition"


def test_ply_limit_does_not_override_a_win() -> None:
    state = replace(game.get_initial_state(), ply=119)
    draw = game.get_next_state(state, "a1-d4")
    assert game.is_terminal(draw) and game.get_winner(draw) is None
    state = replace(position("a1 b1", "d4 g7"), ply=119)
    assert game.get_winner(game.get_next_state(state, "a1-d4")) == 0


@pytest.mark.asyncio
async def test_offline_match(db_session: Session) -> None:
    """Replay a forced back-row win through both LLM players, including one retry."""
    line = "f1-f3 e7-e4 b1-e4 g7-e5 e4-b7 a7-d4 g1-d4 e5-e2 d4-d7".split()
    replies = iter(["a1-a7", *line])
    experiment = Experiment(name="offline", game_name="kamea")
    match = GameMatch(
        experiment=experiment,
        player1=Player(name="White", model_config={}, experiment=experiment),
        player2=Player(name="Black", model_config={}, experiment=experiment),
    )
    db_session.add(match)
    db_session.commit()
    snapshots = MatchStateManager()
    white = LLMPlayer("White", {"model": "offline"})
    black = LLMPlayer("Black", {"model": "offline"})
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost": 0}

    async def scripted_reply(config: dict, messages: list) -> tuple:
        return next(replies), usage, messages, None

    with patch(
        "bgbench.llm.player.complete_prompt", side_effect=scripted_reply
    ) as provider:
        runner = MatchRunner(
            game,
            white,
            black,
            db_session,
            game_id=match.id,
            player1_id=match.player1_id,
            player2_id=match.player2_id,
            match_state_manager=snapshots,
        )
        winner, history, concession = await runner.play_game()

    assert winner is white and concession is None
    assert [step["move"] for step in history] == line
    assert provider.await_count == len(line) + 1
    assert "Illegal move" in json.dumps(provider.await_args_list[1].args[1])

    snapshot = snapshots.get_latest_state(db_session, match.id)
    assert snapshot is not None
    before_win = game.deserialize_state(snapshot.game_state)
    assert before_win.ply == len(line) - 1
    assert game.get_next_state(before_win, line[-1]).winner == 0
