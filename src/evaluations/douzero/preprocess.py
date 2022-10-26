from collections import Counter

import numpy as np

Card2Column = {3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7, 11: 8, 12: 9, 13: 10, 14: 11, 17: 12}

NumOnes2Array = {
    0: np.array([0, 0, 0, 0]),
    1: np.array([1, 0, 0, 0]),
    2: np.array([1, 1, 0, 0]),
    3: np.array([1, 1, 1, 0]),
    4: np.array([1, 1, 1, 1]),
}


def get_obs(infoset, model_type="mlp"):
    """
    This function obtains observations with imperfect information
    from the infoset. It has three branches since we encode
    different features for different positions.

    This function will return dictionary named `obs`. It contains
    several fields. These fields will be used to train the model.
    One can play with those features to improve the performance.

    `position` is a string that can be landlord/landlord_down/landlord_up

    `x_batch` is a batch of features (excluding the hisorical moves).
    It also encodes the action feature

    `z_batch` is a batch of features with hisorical moves only.

    `legal_actions` is the legal moves

    `x_no_action`: the features (exluding the hitorical moves and
    the action features). It does not have the batch dim.

    `z`: same as z_batch but not a batch.
    """
    if model_type == "mlp":
        if infoset.player_position == 'landlord':
            return _get_obs_landlord(infoset)
        elif infoset.player_position == 'landlord_up':
            return _get_obs_landlord_up(infoset)
        elif infoset.player_position == 'landlord_down':
            return _get_obs_landlord_down(infoset)
    elif model_type == "resnet":
        if infoset.player_position not in ["landlord", "landlord_up", "landlord_down"]:
            raise ValueError('Invalid player position.')
        return _get_obs_resnet(infoset, infoset.player_position)
    else:
        raise ValueError("")


def _get_one_hot_array(num_left_cards, max_num_cards):
    """
    A utility function to obtain one-hot endoding
    """
    one_hot = np.zeros(max_num_cards)
    one_hot[num_left_cards - 1] = 1

    return one_hot


def _cards2array(list_cards):
    """
    A utility function that transforms the actions, i.e.,
    A list of integers into card matrix. Here we remove
    the six entries that are always zero and flatten the
    the representations.
    """
    if len(list_cards) == 0:
        return np.zeros(54, dtype=np.int8)

    matrix = np.zeros([4, 13], dtype=np.int8)
    jokers = np.zeros(2, dtype=np.int8)
    counter = Counter(list_cards)
    for card, num_times in counter.items():
        if card < 20:
            matrix[:, Card2Column[card]] = NumOnes2Array[num_times]
        elif card == 20:
            jokers[0] = 1
        elif card == 30:
            jokers[1] = 1
    return np.concatenate((matrix.flatten("F"), jokers))


def _action_seq_list2array(action_seq_list, seq_len=0, model_type="mlp"):
    """
    A utility function to encode the historical moves.
    We encode the historical 15 actions. If there is
    no 15 actions, we pad the features with 0. Since
    three moves is a round in DouDizhu, we concatenate
    the representations for each consecutive three moves.
    Finally, we obtain a 5x162 matrix, which will be fed
    into LSTM for encoding.
    """
    if model_type == "resnet":
        action_seq_array = np.ones((len(action_seq_list), 54)) * -1  # Default Value -1 for not using area
        empty_len = len(action_seq_list) - seq_len
        for row, list_cards in enumerate(action_seq_list):
            if list_cards or row >= empty_len:
                action_seq_array[row, :] = _cards2array(list_cards)
    else:
        action_seq_array = np.zeros((len(action_seq_list), 54))
        for row, list_cards in enumerate(action_seq_list):
            action_seq_array[row, :] = _cards2array(list_cards)
        action_seq_array = action_seq_array.reshape(5, 162)
    return action_seq_array


def _process_action_seq(sequence, length=15, model_type="mlp"):
    """
    A utility function encoding historical moves. We
    encode 15 moves. If there is no 15 moves, we pad
    with zeros.
    """
    sequence = sequence[-length:].copy()
    if model_type == "resnet":
        sequence = sequence[::-1]
    if len(sequence) < length:
        empty_sequence = [[] for _ in range(length - len(sequence))]
        empty_sequence.extend(sequence)
        sequence = empty_sequence
    return sequence


def _get_one_hot_bomb(bomb_num):
    """
    A utility function to encode the number of bombs
    into one-hot representation.
    """
    one_hot = np.zeros(15)
    one_hot[bomb_num] = 1
    return one_hot


def _get_obs_landlord(infoset):
    """
    Obttain the landlord features. See Table 4 in
    https://arxiv.org/pdf/2106.06135.pdf
    """
    num_legal_actions = len(infoset.legal_actions)
    my_handcards = _cards2array(infoset.player_hand_cards)
    my_handcards_batch = np.repeat(my_handcards[np.newaxis, :], num_legal_actions, axis=0)

    other_handcards = _cards2array(infoset.other_hand_cards)
    other_handcards_batch = np.repeat(other_handcards[np.newaxis, :], num_legal_actions, axis=0)

    last_action = _cards2array(infoset.last_move)
    last_action_batch = np.repeat(last_action[np.newaxis, :], num_legal_actions, axis=0)

    my_action_batch = np.zeros(my_handcards_batch.shape)
    for j, action in enumerate(infoset.legal_actions):
        my_action_batch[j, :] = _cards2array(action)

    landlord_up_num_cards_left = _get_one_hot_array(infoset.num_cards_left_dict["landlord_up"], 17)
    landlord_up_num_cards_left_batch = np.repeat(landlord_up_num_cards_left[np.newaxis, :], num_legal_actions, axis=0)

    landlord_down_num_cards_left = _get_one_hot_array(infoset.num_cards_left_dict["landlord_down"], 17)
    landlord_down_num_cards_left_batch = np.repeat(
        landlord_down_num_cards_left[np.newaxis, :], num_legal_actions, axis=0
    )

    landlord_up_played_cards = _cards2array(infoset.played_cards["landlord_up"])
    landlord_up_played_cards_batch = np.repeat(landlord_up_played_cards[np.newaxis, :], num_legal_actions, axis=0)

    landlord_down_played_cards = _cards2array(infoset.played_cards["landlord_down"])
    landlord_down_played_cards_batch = np.repeat(landlord_down_played_cards[np.newaxis, :], num_legal_actions, axis=0)

    bomb_num = _get_one_hot_bomb(infoset.bomb_num)
    bomb_num_batch = np.repeat(bomb_num[np.newaxis, :], num_legal_actions, axis=0)

    x_batch = np.hstack(
        (
            my_handcards_batch,
            other_handcards_batch,
            last_action_batch,
            landlord_up_played_cards_batch,
            landlord_down_played_cards_batch,
            landlord_up_num_cards_left_batch,
            landlord_down_num_cards_left_batch,
            bomb_num_batch,
            my_action_batch,
        )
    )
    x_no_action = np.hstack(
        (
            my_handcards,
            other_handcards,
            last_action,
            landlord_up_played_cards,
            landlord_down_played_cards,
            landlord_up_num_cards_left,
            landlord_down_num_cards_left,
            bomb_num,
        )
    )
    z = _action_seq_list2array(_process_action_seq(infoset.card_play_action_seq))
    z_batch = np.repeat(z[np.newaxis, :, :], num_legal_actions, axis=0)
    obs = {
        "position": "landlord",
        "x_batch": x_batch.astype(np.float32),
        "z_batch": z_batch.astype(np.float32),
        "legal_actions": infoset.legal_actions,
        "x_no_action": x_no_action.astype(np.int8),
        "z": z.astype(np.int8),
    }
    return obs


def _get_obs_landlord_up(infoset):
    """
    Obttain the landlord_up features. See Table 5 in
    https://arxiv.org/pdf/2106.06135.pdf
    """
    num_legal_actions = len(infoset.legal_actions)
    my_handcards = _cards2array(infoset.player_hand_cards)
    my_handcards_batch = np.repeat(my_handcards[np.newaxis, :], num_legal_actions, axis=0)

    other_handcards = _cards2array(infoset.other_hand_cards)
    other_handcards_batch = np.repeat(other_handcards[np.newaxis, :], num_legal_actions, axis=0)

    last_action = _cards2array(infoset.last_move)
    last_action_batch = np.repeat(last_action[np.newaxis, :], num_legal_actions, axis=0)

    my_action_batch = np.zeros(my_handcards_batch.shape)
    for j, action in enumerate(infoset.legal_actions):
        my_action_batch[j, :] = _cards2array(action)

    last_landlord_action = _cards2array(infoset.last_move_dict["landlord"])
    last_landlord_action_batch = np.repeat(last_landlord_action[np.newaxis, :], num_legal_actions, axis=0)
    landlord_num_cards_left = _get_one_hot_array(infoset.num_cards_left_dict["landlord"], 20)
    landlord_num_cards_left_batch = np.repeat(landlord_num_cards_left[np.newaxis, :], num_legal_actions, axis=0)

    landlord_played_cards = _cards2array(infoset.played_cards["landlord"])
    landlord_played_cards_batch = np.repeat(landlord_played_cards[np.newaxis, :], num_legal_actions, axis=0)

    last_teammate_action = _cards2array(infoset.last_move_dict["landlord_down"])
    last_teammate_action_batch = np.repeat(last_teammate_action[np.newaxis, :], num_legal_actions, axis=0)
    teammate_num_cards_left = _get_one_hot_array(infoset.num_cards_left_dict["landlord_down"], 17)
    teammate_num_cards_left_batch = np.repeat(teammate_num_cards_left[np.newaxis, :], num_legal_actions, axis=0)

    teammate_played_cards = _cards2array(infoset.played_cards["landlord_down"])
    teammate_played_cards_batch = np.repeat(teammate_played_cards[np.newaxis, :], num_legal_actions, axis=0)

    bomb_num = _get_one_hot_bomb(infoset.bomb_num)
    bomb_num_batch = np.repeat(bomb_num[np.newaxis, :], num_legal_actions, axis=0)

    x_batch = np.hstack(
        (
            my_handcards_batch,
            other_handcards_batch,
            landlord_played_cards_batch,
            teammate_played_cards_batch,
            last_action_batch,
            last_landlord_action_batch,
            last_teammate_action_batch,
            landlord_num_cards_left_batch,
            teammate_num_cards_left_batch,
            bomb_num_batch,
            my_action_batch,
        )
    )
    x_no_action = np.hstack(
        (
            my_handcards,
            other_handcards,
            landlord_played_cards,
            teammate_played_cards,
            last_action,
            last_landlord_action,
            last_teammate_action,
            landlord_num_cards_left,
            teammate_num_cards_left,
            bomb_num,
        )
    )
    z = _action_seq_list2array(_process_action_seq(infoset.card_play_action_seq))
    z_batch = np.repeat(z[np.newaxis, :, :], num_legal_actions, axis=0)
    obs = {
        "position": "landlord_up",
        "x_batch": x_batch.astype(np.float32),
        "z_batch": z_batch.astype(np.float32),
        "legal_actions": infoset.legal_actions,
        "x_no_action": x_no_action.astype(np.int8),
        "z": z.astype(np.int8),
    }
    return obs


def _get_obs_landlord_down(infoset):
    """
    Obttain the landlord_down features. See Table 5 in
    https://arxiv.org/pdf/2106.06135.pdf
    """
    num_legal_actions = len(infoset.legal_actions)
    my_handcards = _cards2array(infoset.player_hand_cards)
    my_handcards_batch = np.repeat(my_handcards[np.newaxis, :], num_legal_actions, axis=0)

    other_handcards = _cards2array(infoset.other_hand_cards)
    other_handcards_batch = np.repeat(other_handcards[np.newaxis, :], num_legal_actions, axis=0)

    last_action = _cards2array(infoset.last_move)
    last_action_batch = np.repeat(last_action[np.newaxis, :], num_legal_actions, axis=0)

    my_action_batch = np.zeros(my_handcards_batch.shape)
    for j, action in enumerate(infoset.legal_actions):
        my_action_batch[j, :] = _cards2array(action)

    last_landlord_action = _cards2array(infoset.last_move_dict["landlord"])
    last_landlord_action_batch = np.repeat(last_landlord_action[np.newaxis, :], num_legal_actions, axis=0)
    landlord_num_cards_left = _get_one_hot_array(infoset.num_cards_left_dict["landlord"], 20)
    landlord_num_cards_left_batch = np.repeat(landlord_num_cards_left[np.newaxis, :], num_legal_actions, axis=0)

    landlord_played_cards = _cards2array(infoset.played_cards["landlord"])
    landlord_played_cards_batch = np.repeat(landlord_played_cards[np.newaxis, :], num_legal_actions, axis=0)

    last_teammate_action = _cards2array(infoset.last_move_dict["landlord_up"])
    last_teammate_action_batch = np.repeat(last_teammate_action[np.newaxis, :], num_legal_actions, axis=0)
    teammate_num_cards_left = _get_one_hot_array(infoset.num_cards_left_dict["landlord_up"], 17)
    teammate_num_cards_left_batch = np.repeat(teammate_num_cards_left[np.newaxis, :], num_legal_actions, axis=0)

    teammate_played_cards = _cards2array(infoset.played_cards["landlord_up"])
    teammate_played_cards_batch = np.repeat(teammate_played_cards[np.newaxis, :], num_legal_actions, axis=0)

    landlord_played_cards = _cards2array(infoset.played_cards["landlord"])
    landlord_played_cards_batch = np.repeat(landlord_played_cards[np.newaxis, :], num_legal_actions, axis=0)

    bomb_num = _get_one_hot_bomb(infoset.bomb_num)
    bomb_num_batch = np.repeat(bomb_num[np.newaxis, :], num_legal_actions, axis=0)

    x_batch = np.hstack(
        (
            my_handcards_batch,
            other_handcards_batch,
            landlord_played_cards_batch,
            teammate_played_cards_batch,
            last_action_batch,
            last_landlord_action_batch,
            last_teammate_action_batch,
            landlord_num_cards_left_batch,
            teammate_num_cards_left_batch,
            bomb_num_batch,
            my_action_batch,
        )
    )
    x_no_action = np.hstack(
        (
            my_handcards,
            other_handcards,
            landlord_played_cards,
            teammate_played_cards,
            last_action,
            last_landlord_action,
            last_teammate_action,
            landlord_num_cards_left,
            teammate_num_cards_left,
            bomb_num,
        )
    )
    z = _action_seq_list2array(_process_action_seq(infoset.card_play_action_seq))
    z_batch = np.repeat(z[np.newaxis, :, :], num_legal_actions, axis=0)
    obs = {
        "position": "landlord_down",
        "x_batch": x_batch.astype(np.float32),
        "z_batch": z_batch.astype(np.float32),
        "legal_actions": infoset.legal_actions,
        "x_no_action": x_no_action.astype(np.int8),
        "z": z.astype(np.int8),
    }
    return obs


def _get_obs_resnet(infoset, position):
    num_legal_actions = len(infoset.legal_actions)
    my_handcards = _cards2array(infoset.player_hand_cards)
    my_handcards_batch = np.repeat(my_handcards[np.newaxis, :],
                                   num_legal_actions, axis=0)

    other_handcards = _cards2array(infoset.other_hand_cards)
    other_handcards_batch = np.repeat(other_handcards[np.newaxis, :],
                                      num_legal_actions, axis=0)

    position_map = {
        "landlord": [1, 0, 0],
        "landlord_up": [0, 1, 0],
        "landlord_down": [0, 0, 1]
    }
    position_info = np.array(position_map[position])
    position_info_batch = np.repeat(position_info[np.newaxis, :],
                                    num_legal_actions, axis=0)

    bid_info = np.array(infoset.bid_info).flatten()
    bid_info_batch = np.repeat(bid_info[np.newaxis, :],
                               num_legal_actions, axis=0)

    multiply_info = np.array(infoset.multiply_info)
    multiply_info_batch = np.repeat(multiply_info[np.newaxis, :],
                                    num_legal_actions, axis=0)

    three_landlord_cards = _cards2array(infoset.three_landlord_cards)
    three_landlord_cards_batch = np.repeat(three_landlord_cards[np.newaxis, :],
                                           num_legal_actions, axis=0)

    last_action = _cards2array(infoset.last_move)
    last_action_batch = np.repeat(last_action[np.newaxis, :],
                                  num_legal_actions, axis=0)

    my_action_batch = np.zeros(my_handcards_batch.shape)
    for j, action in enumerate(infoset.legal_actions):
        my_action_batch[j, :] = _cards2array(action)

    landlord_num_cards_left = _get_one_hot_array(
        infoset.num_cards_left_dict['landlord'], 20)
    landlord_num_cards_left_batch = np.repeat(
        landlord_num_cards_left[np.newaxis, :],
        num_legal_actions, axis=0)

    landlord_up_num_cards_left = _get_one_hot_array(
        infoset.num_cards_left_dict['landlord_up'], 17)
    landlord_up_num_cards_left_batch = np.repeat(
        landlord_up_num_cards_left[np.newaxis, :],
        num_legal_actions, axis=0)

    landlord_down_num_cards_left = _get_one_hot_array(
        infoset.num_cards_left_dict['landlord_down'], 17)
    landlord_down_num_cards_left_batch = np.repeat(
        landlord_down_num_cards_left[np.newaxis, :],
        num_legal_actions, axis=0)

    other_handcards_left_list = []
    for pos in ["landlord", "landlord_up", "landlord_up"]:
        if pos != position:
            other_handcards_left_list.extend(infoset.all_handcards[pos])

    landlord_played_cards = _cards2array(
        infoset.played_cards['landlord'])
    landlord_played_cards_batch = np.repeat(
        landlord_played_cards[np.newaxis, :],
        num_legal_actions, axis=0)

    landlord_up_played_cards = _cards2array(
        infoset.played_cards['landlord_up'])
    landlord_up_played_cards_batch = np.repeat(
        landlord_up_played_cards[np.newaxis, :],
        num_legal_actions, axis=0)

    landlord_down_played_cards = _cards2array(
        infoset.played_cards['landlord_down'])
    landlord_down_played_cards_batch = np.repeat(
        landlord_down_played_cards[np.newaxis, :],
        num_legal_actions, axis=0)

    bomb_num = _get_one_hot_bomb(
        infoset.bomb_num)
    bomb_num_batch = np.repeat(
        bomb_num[np.newaxis, :],
        num_legal_actions, axis=0)
    num_cards_left = np.hstack((
        landlord_num_cards_left,  # 20
        landlord_up_num_cards_left,  # 17
        landlord_down_num_cards_left))

    x_batch = np.hstack((
        bid_info_batch,  # 12
        multiply_info_batch))  # 3
    x_no_action = np.hstack((
        bid_info,
        multiply_info))
    z =np.vstack((
        num_cards_left,
        my_handcards,  # 54
        other_handcards,  # 54
        three_landlord_cards,  # 54
        landlord_played_cards,  # 54
        landlord_up_played_cards,  # 54
        landlord_down_played_cards,  # 54
        _action_seq_list2array(
            _process_action_seq(
                infoset.card_play_action_seq, 32, model_type="resnet"
            ),
            seq_len=len(infoset.card_play_action_seq),
            model_type="resnet"
        )
    ))

    _z_batch = np.repeat(
        z[np.newaxis, :, :],
        num_legal_actions, axis=0)
    my_action_batch = my_action_batch[:,np.newaxis,:]
    z_batch = np.zeros([len(_z_batch),40,54],int)
    for i in range(0,len(_z_batch)):
        z_batch[i] = np.vstack((my_action_batch[i],_z_batch[i]))
    obs = {
        'position': position,
        'x_batch': x_batch.astype(np.float32),
        'z_batch': z_batch.astype(np.float32),
        'legal_actions': infoset.legal_actions,
        'x_no_action': x_no_action.astype(np.int8),
        'z': z.astype(np.int8),
    }
    return obs

