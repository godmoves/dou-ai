"""
    该模块提供了对接飞书工具类。
"""
import json
import logging
import os
import ssl

import requests

# pylint: disable=protected-access
# noinspection PyProtectedMember
ssl._create_default_https_context = ssl._create_unverified_context

DEFAULT_WEBHOOK_URL = "https://open.feishu.cn/open-apis/bot/v2/hook/17449b50-5725-423a-9061-9cdec8b5973b"
feishu_url = os.getenv("DOU_FEISHU_HOOK", default=DEFAULT_WEBHOOK_URL)


def send_feishu_text_message(content):
    data = json.dumps({"msg_type": "text", "content": {"text": str(content)}})
    try:
        requests.post(feishu_url, data=bytes(data, 'utf8'), timeout=3)
    except requests.exceptions.Timeout:
        logging.error("send feishu timeout")


def send_feishu_card_text_message(title, text, color):
    data = json.dumps(
        {
            "msg_type": "interactive",
            "card": {
                "header": {"template": str(color), "title": {"content": str(title), "tag": "plain_text"}},
                "config": {"wide_screen_mode": True},
                "elements": [{"content": text, "tag": "markdown"}],
            },
        }
    )
    try:
        requests.post(feishu_url, data=bytes(data, 'utf8'), timeout=3)
    except requests.exceptions.Timeout:
        logging.error("send feishu timeout")


def send_feishu_card_dict_message(title, dic, color):
    s = ""
    for key, value in dic.items():
        s = s + "**" + key + "**: " + str(value) + '\n'
    data = json.dumps(
        {
            "msg_type": "interactive",
            "card": {
                "header": {"template": str(color), "title": {"content": str(title), "tag": "plain_text"}},
                "config": {"wide_screen_mode": True},
                "elements": [{"content": s, "tag": "markdown"}],
            },
        }
    )
    try:
        requests.post(feishu_url, data=bytes(data, 'utf8'), timeout=3)
    except requests.exceptions.Timeout:
        logging.error("send feishu timeout")


def send_table_card_table_message(title, info_list):
    elements = []
    hr = {"tag": "hr"}
    for elm in info_list:
        row = {}
        s = ""
        for key, value in elm.items():
            s = s + "**" + key + "**: " + value + '\n'
        row["tag"] = "div"
        row["text"] = {"content": s, "tag": "lark_md"}
        elements.append(row)
        elements.append(hr)

    default_json = {
        "msg_type": "interactive",
        "card": {
            "config": {
                "wide_screen_mode": True,
            },
            "elements": elements,
            "header": {"template": "blue", "title": {"content": f"{title}", "tag": "plain_text"}},
        },
    }
    data = json.dumps(default_json)
    try:
        resp = requests.post(feishu_url, data=bytes(data, 'utf8'), timeout=10)
        print(resp.text)
    except requests.exceptions.Timeout:
        logging.error("send feishu timeout")
