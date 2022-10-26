import copy

from envs.game import GameEnv
from envs.env import DummyAgent
from evaluations.random_agent import RandomAgent

random_players = {
    "first": RandomAgent("random_first"),
    "second": RandomAgent("random_second"),
    "third": RandomAgent("random_third"),
}

dummy_players = {
    "first": DummyAgent("dummy_first"),
    "second": DummyAgent("dummy_second"),
    "third": DummyAgent("dummy_third"),
}

dummy_random_players = {
    "first": DummyAgent("first", name="dummy_first"),
    "second": DummyAgent("second", name="dummy_second"),
    "third": DummyAgent("third", name="dummy_third"),

    "landlord": RandomAgent("Ours"),
    "landlord_up": RandomAgent("Ours"),
    "landlord_down": RandomAgent("Ours"),
}

init_cards = {
    "first": [3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 20, 30],
    "second": [3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 10],
    "third": [11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 17],
    "three_landlord_cards": [17, 17, 17]
}


def test_no_bid():
    game = GameEnv(dummy_players)
    game.card_play_init(copy.deepcopy(init_cards))
    dummy_players["first"].set_action([0], 0)
    dummy_players["second"].set_action([0], 0)
    dummy_players["third"].set_action([0], 0)

    assert game.acting_player_position == "first"
    assert game.game_infoset.legal_actions == [[0], [1], [2], [3]]
    game.step()

    assert game.acting_player_position == "second"
    assert game.game_infoset.legal_actions == [[0], [1], [2], [3]]
    game.step()

    assert game.acting_player_position == "third"
    assert game.game_infoset.legal_actions == [[0], [1], [2], [3]]
    game.step()

    assert game.game_over is True
    assert game.winner == "draw"


def test_one_bid():
    game = GameEnv(dummy_players)
    game.card_play_init(copy.deepcopy(init_cards))
    dummy_players["first"].set_action([3], 0)

    assert game.acting_player_position == "first"
    assert game.game_infoset.legal_actions == [[0], [1], [2], [3]]
    game.step()

    assert game.player_position_to_order == {
        "landlord": "first",
        "landlord_up": "third",
        "landlord_down": "second",
    }

    assert game.phase == "play"
    assert game.acting_player_position == "landlord"
    assert game.game_infoset.bid_score_dict == {
        "first": 3,
        "second": -1,
        "third": -1,
        "landlord": 3,
        "landlord_up": -1,
        "landlord_down": -1
    }

    assert game.game_over is False
    assert game.winner is None


def test_two_bid():
    game = GameEnv(dummy_random_players)
    game.card_play_init(copy.deepcopy(init_cards))
    dummy_random_players["first"].set_action([0], 0)
    dummy_random_players["second"].set_action([3], 0)

    assert game.acting_player_position == "first"
    assert game.game_infoset.legal_actions == [[0], [1], [2], [3]]
    game.step()

    assert game.acting_player_position == "second"
    assert game.game_infoset.legal_actions == [[0], [1], [2], [3]]
    game.step()

    assert game.game_infoset.bid_action_seq == [0, 3]
    assert game.game_infoset.bid_score_dict == {
        "first": 0,
        "second": 3,
        "third": -1,
        "landlord": 3,
        "landlord_up": 0,
        "landlord_down": -1
    }
    assert game.player_position_to_order == {
        "landlord": "second",
        "landlord_up": "first",
        "landlord_down": "third",
    }

    assert game.phase == "play"
    assert game.acting_player_position == "landlord"

    assert game.info_sets["landlord"].player_hand_cards == init_cards["second"] + init_cards["three_landlord_cards"]
    assert game.info_sets["landlord_down"].player_hand_cards == init_cards["third"]
    assert game.info_sets["landlord_up"].player_hand_cards == init_cards["first"]

    assert game.game_over is False
    assert game.winner is None

    while not game.game_over:
        game.step()
    game.done()


def test_all_bid():
    game = GameEnv(dummy_random_players)
    game.card_play_init(copy.deepcopy(init_cards))
    dummy_random_players["first"].set_action([1], 0)
    dummy_random_players["second"].set_action([2], 0)
    dummy_random_players["third"].set_action([3], 0)

    assert game.acting_player_position == "first"
    assert game.game_infoset.legal_actions == [[0], [1], [2], [3]]
    game.step()
    assert game.game_infoset.is_bid_phase is True

    assert game.acting_player_position == "second"
    assert game.game_infoset.legal_actions == [[0], [2], [3]]
    game.step()
    assert game.game_infoset.is_bid_phase is True

    assert game.acting_player_position == "third"
    assert game.game_infoset.legal_actions == [[0], [3]]
    game.step()
    assert game.game_infoset.is_bid_phase is False

    assert game.game_over is False
    assert game.winner is None
    assert game.phase == "play"
    assert game.acting_player_position == "landlord"
    assert game.info_sets["landlord"].player_hand_cards == init_cards["third"] + init_cards["three_landlord_cards"]
    assert game.info_sets["landlord_down"].player_hand_cards == init_cards["first"]
    assert game.info_sets["landlord_up"].player_hand_cards == init_cards["second"]
    assert game.game_infoset.bid_score_dict == {
        "first": 1,
        "second": 2,
        "third": 3,
        "landlord": 3,
        "landlord_up": 2,
        "landlord_down": 1
    }
    assert game.game_infoset.bid_action_seq == [1, 2, 3]

    while not game.game_over:
        game.step()
    game.done()

    # game.save_replay()


if __name__ == "__main__":
    test_no_bid()
    test_one_bid()
    test_two_bid()
    test_all_bid()
