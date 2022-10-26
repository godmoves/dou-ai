from envs.move_detector import get_move_type
from envs.game_utils import *


def test_get_move_type():
    # plane with wrong wing size
    move = [3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 11, 11, 11, 13, 13]
    move_type = get_move_type(move)
    assert move_type["type"] == TYPE_15_WRONG

    # plane with continuous trio in wing
    move = [3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 11]
    move_type = get_move_type(move)
    assert move_type["type"] == TYPE_15_WRONG


if __name__ == "__main__":
    test_get_move_type()
