import json
import sqlite3


# Database structure:
# battle_id: 唯一游戏ID,
# player_id: 人类玩家ID,
# level: 人类玩家等级,
# elo: 人类玩家等级分,
# coin: 人类玩家剩余金币,
# teammate_ai_level: 队友AI等级,
# opponent_ai_level: 对手AI等级,
# player_order: 人类玩家在本局游戏中叫分顺序(1:first/2:second/3:third),
# player_position: 人类玩家在本局游戏中的身份(0:landlord/1:peasant),
# human_win: 本局游戏人类是否胜利(1:胜利/-1:失败/0:平局),
# human_score: 本局人类的得分,
# bid_len: 叫分阶段的长度,
# move_len: 打牌阶段的长度,
# detail: 游戏细节, 整个json文件,
# time_start: 本局的开始时间,
# game_type: 游戏类型(0:pve/1:pvp).
def connect_to_db(db_path):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    cursor = conn.cursor()

    cmd_check_table = """SELECT count(*) FROM sqlite_master WHERE
                         type=\'table\' AND name=\'doudizhu_replays\';"""
    ret = cursor.execute(cmd_check_table).fetchone()[0]

    cmd_create_table_if_not_exist = """
        CREATE TABLE IF NOT EXISTS doudizhu_replays
        (idx INT PRIMARY KEY,
         battle_id TEXT NOT NULL,
         player_id INT NOT NULL,
         level INT NOT NULL,
         elo INT NOT NULL,
         coin INT NOT NULL,
         player_order INT NOT NULL,
         player_position INT NOT NULL,
         teammate_ai_level INT NOT NULL,
         opponent_ai_level INT NOT NULL,
         human_win INT NOT NULL,
         human_score INT NOT NULL,
         bid_len INT NOT NULL,
         move_len INT NOT NULL,
         detail TEXT NOT NULL,
         time_start INT NOT NULL,
         game_type INT NOT NULL);"""
    cursor.execute(cmd_create_table_if_not_exist)

    if ret == 0:
        print("Create new table: doudizhu_replays.")
        conn.commit()

    print("Connect to database: {}".format(db_path))
    return conn


def savefile_to_db(conn, file):
    if isinstance(file, str):
        data = json.loads(file)
    else:
        data = file

    battle_id = data["battleId"]
    human_player = [p for p in data["playerInfo"] if p["agentInfo"]["name"] == "Human"]
    landlord_players = [p for p in data["playerInfo"] if p["role"] == "landlord"]
    # Try to find human from bid players.
    if len(human_player) == 0:
        human_player = [p for p in data["bidPlayerInfo"] if p["agentInfo"]["name"] == "Human"]
    if len(human_player) > 0 and len(landlord_players) <= 1:
        human_player = human_player[0]
        player_id = human_player["id"]
        level = human_player["agentInfo"]["level"]
        elo = human_player["agentInfo"].get("elo", -1)
        coin = human_player["agentInfo"].get("coin", -1)
        order = human_player["index"]
        position = {"landlord": 0, "peasant": 1}.get([human_player["role"]], -1)
        if len(human_player) == 1:
            # pve games
            peasant_ai_player = [p for p in data["playerInfo"] if p["agentInfo"]["name"] != "Human" and p["role"] == "peasant"]
            landlord_ai_player = [p for p in data["playerInfo"] if p["agentInfo"]["name"] != "Human" and p["role"] == "landlord"]
            teammate_ai_level = -1 if position == 0 else peasant_ai_player[0]["agentInfo"]["level"]
            opponent_ai_level = peasant_ai_player[0]["agentInfo"]["level"] if position == 0 else landlord_ai_player[0]["agentInfo"]["level"]
        else:
            # pvp games
            teammate_ai_level = -1
            opponent_ai_level = -1
        human_win = 0
        if data["result"]["winner"] == "landlord":
            human_win = 1 if position == 0 else -1
        elif data["result"]["winner"] == "peasant":
            human_win = 1 if position == 1 else -1
        base_score = abs(data["result"]["score"])
        if data["result"]["winner"] == "landlord":
            base_score = base_score // 2
        if position == 0:
            base_score = base_score * 2
        human_score = base_score * human_win
        game_type = 0 if len(human_player) == 1 else 1
    else:
        player_id, level, elo, coin, order = -1, -1, -1, -1, -1
        position, teammate_ai_level, opponent_ai_level = -1, -1, -1
        human_win, human_score, game_type = -1, -1, -1
    bid_len = len(data["bidHistory"])
    move_len = len(data["moveHistory"])
    detail = file.replace("\"", "'")
    time_start = data["result"].get("time_start", -1)

    cmd_insert = """INSERT INTO doudizhu_replays (battle_id, player_id, level,
        elo, coin, player_order, player_position, teammate_ai_level, opponent_ai_level,
        human_win, human_score, bid_len, move_len, detail, time_start, game_type)
        VALUES (\"{}\", {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, \"{}\", {}, {})
    """.format(
        battle_id, player_id, level, elo, coin, order, position, teammate_ai_level,
        opponent_ai_level, human_win, human_score, bid_len, move_len, detail, time_start, game_type)

    conn.execute(cmd_insert)
    conn.commit()

    print("Save replay {}, player ID {} to database.".format(battle_id, player_id))
    return data


def getfile_from_db(conn, filename):
    if filename.endswith(".json"):
        filename = filename[:-5]
    cmd_getfile = "SELECT detail from doudizhu_replays WHERE battle_id=\"{}\"".format(filename)
    file = conn.execute(cmd_getfile).fetchone()[0]
    return file
