import json
import os

from flask import Flask
from flask import request
from flask import Response
from flask_cors import CORS

from server.database_utils import connect_to_db, savefile_to_db, getfile_from_db


app = Flask(__name__)
CORS(app)


REPLAY_DB_PATH = "/cephfs/HZ-AI/project/doudizhu/replays/replay.db"
CONN = connect_to_db(REPLAY_DB_PATH)


@app.route("/tournament/getfile", methods=["GET"])
def getfile():
    if request.method == "GET":
        file = request.args.get("file")
        # If replay content is given, return it directly.
        if file is not None:
            return Response(file)
        # If replay name is given, get replay from saved file.
        filename = request.args["filename"]
        file = getfile_from_db(CONN, filename)
        return Response(file)


@app.route("/tournament/savefile", methods=["POST"])
def savefile():
    if request.method == "POST":
        file = request.form["file"]
        json_data = {}
        try:
            json_data = savefile_to_db(CONN, file)
        except Exception as e:
            # there is an error in the json file.
            print("Error in save replay:", e)
        return Response(json.dumps(json_data))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Agent backend")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=os.getenv("port", default=8000))
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=args.debug)
