"""
用来设置 logging
"""
import datetime
import logging.handlers
import os
import pathlib
import pickle
import socket
from utils import feishu_utils


DEFAULT_LOG_DIR = os.environ.get("DOU_LOGS_DIR", "/tmp/dou_ai/online/logs/")

COLLECTED_RECORDER = "_collected"
INIT_DATE_STR = datetime.datetime.now().strftime("%Y-%m-%d")
HOSTNAME = socket.gethostname()
LOG_DIR = INIT_DATE_STR + "_" + HOSTNAME
SEND_FEISHU_EXCEPTION_MESSAGE = bool(int(os.environ.get("DOU_SEND_FEISHU_EXCEPTION", "0")))


def get_log_dir():
    return LOG_DIR


def _no_collected_record_filter(record):
    """
    用于过滤来自 record 的日志
    """
    return record.name != COLLECTED_RECORDER


def init_collected_logging(log_dir):
    process_pid = os.getpid()
    collected_formatter = logging.Formatter(
        fmt='{"time": "%(asctime)s", "message": %(message)s}',
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log_file = log_dir / f"collected-{process_pid}.log"
    filelog_handler = logging.handlers.TimedRotatingFileHandler(log_file, when="H", backupCount=9999)
    filelog_handler.setFormatter(collected_formatter)
    filelog_handler.setLevel(os.environ.get("DOU_COLLECTED_LOGLEVEL", "INFO"))
    logger = logging.getLogger(COLLECTED_RECORDER)
    logger.addHandler(filelog_handler)
    logging.info("write collected records to: %s", log_file)


def init_online_logging(force=False):
    process_pid = os.getpid()
    log_dir = pathlib.Path(DEFAULT_LOG_DIR) / get_log_dir()
    log_dir.mkdir(exist_ok=True, parents=True)
    common_formatter = logging.Formatter(
        fmt="[%(levelname)s][%(asctime)s][%(pathname)s:%(lineno)d][%(process)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    log_file = log_dir / f"inspir-dou-{process_pid}.log"
    filelog_handler = logging.handlers.RotatingFileHandler(log_file, maxBytes=1024 * 1024 * 10, backupCount=10)
    filelog_handler.setFormatter(common_formatter)
    filelog_handler.setLevel(os.environ.get("DOU_FILE_LOGLEVEL", "WARNING"))
    filelog_handler.addFilter(_no_collected_record_filter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(common_formatter)
    stream_handler.addFilter(_no_collected_record_filter)

    logging.basicConfig(
        format="[%(levelname)s][%(asctime)s][%(pathname)s:%(lineno)d][%(process)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=os.environ.get("DOU_STD_LOGLEVEL", "INFO"),
        handlers=[stream_handler, filelog_handler],
        force=force,
    )
    logging.info("recording warning level logs to %s", log_file)
    init_collected_logging(log_dir)


def send_feishu_exception_message(event_id, dump_obj):
    dump_message = {
        "机器名称": f"{HOSTNAME}",
        "错误接口": f"{event_id}",
        "错误内容": f"{dump_obj}",
    }
    feishu_utils.send_feishu_card_dict_message(f"接口 {event_id} 错误", dump_message, "red")


def exception_dump(event_id, dump_obj):
    dump_dir = pathlib.Path(DEFAULT_LOG_DIR) / get_log_dir() / "exceptions"
    dump_dir.mkdir(exist_ok=True, parents=True)
    time_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    dump_file = dump_dir / f"{time_str}_{event_id}.pkl"
    logging.info("dump event contents %s to %s", event_id, dump_file)
    if SEND_FEISHU_EXCEPTION_MESSAGE:
        send_feishu_exception_message(event_id, dump_obj)
    with open(dump_file, "ab") as f:
        pickle.dump(dump_obj, f)
