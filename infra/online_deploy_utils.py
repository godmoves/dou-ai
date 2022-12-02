# -*- coding: utf-8 -*-
import logging
import os
import hashlib
import pathlib
import glob
import shutil

import argparse
import toml
import time

import feishu_utils

debug = False
env_path = "./dou_env"
online_mode_file = "./config/mode.toml"
config_file = "./config/online.toml"
# 镜像中的临时目录
temp_dir = "/tmp/dou/online_models/"
comma_character = "."
DEFAULT_WEBHOOK_URL = "https://open.feishu.cn/open-apis/bot/v2/hook/d8967c5c-c465-464c-bf3f-4d217be7f6c6"
web_hook_url = os.getenv("feishu_hook", default=DEFAULT_WEBHOOK_URL)

parser = argparse.ArgumentParser()
parser.add_argument("-m", "--method", type=str, default="paste")
parser.add_argument("-p", "--model_path_list", type=str, nargs='+', default=[])
parser.add_argument("-c", "--online_mode_file", type=str, default=online_mode_file)
parser.add_argument("-t", "--temp_dir", type=str, default=temp_dir)
parser.add_argument("-s", "--scenario", type=str, default="")
parser.add_argument("-q", "--ci_commit", type=str, default="")
args = parser.parse_args()

logger = logging.getLogger(__name__)
logging.basicConfig(level="INFO")

def get_online_config_path(online_mode_file, scenario):
    """从toml配置文件中获取部署场景

    Parameters:
        toml_file - 配置文件路径
    Returns:
        模型文件路径
        """
    try:
        if scenario:
            online_mode_toml = toml.load(online_mode_file)
            online_mode_toml["config"]["mode"] = scenario
            with open(online_mode_file, "w", encoding="utf-8") as fs:
                toml.dump(online_mode_toml, fs)
        else:
            online_mode_toml = toml.load(online_mode_file)
            scenario = online_mode_toml["config"]["mode"]
        return f"./config/{scenario.lower()}_config/online.toml"
    except (FileNotFoundError, toml.TomlDecodeError, IOError, KeyError) as e:
        if isinstance(e, FileNotFoundError):
            feishu_utils.send_feishu_card_dict_message("获取场景配置路径出错", {"error_message": f"{online_mode_file}文件不存在"},
                                                       "red")
        elif isinstance(e, toml.TomlDecodeError):
            feishu_utils.send_feishu_card_dict_message("获取场景配置路径出错", {"error_message": f"{online_mode_file}文件不存在"},
                                                       "red")
        elif isinstance(e, IOError):
            feishu_utils.send_feishu_card_dict_message("获取场景配置路径出错", {"error_message": f"{online_mode_file}文件不存在"},
                                                       "red")
        elif isinstance(e, KeyError):
            feishu_utils.send_feishu_card_dict_message(
                "获取场景配置路径出错",
                {
                    "error_message": f"{online_mode_file}文件不存在model path"
                },
                "red")


def gen_env_file(content, env_path):
    try:
        with open(env_path, "w", encoding="utf-8") as f:
            f.write(content)
    except IOError:
        feishu_utils.send_feishu_card_dict_message("生成commit sha文件失败", {"error_message": "commit sha文件写入失败"}, "red")


def get_model_path(config_file):
    """从toml配置文件中获取模型路径

    Parameters:
        toml_file - 配置文件路径
    Returns:
        模型文件路径
    """
    try:

        online_config_toml = toml.load(config_file)
        online_config = online_config_toml["config"]
        online_config_version = online_config["version"]
        online_commit_sha = args.ci_commit[0:8]
        online_commit_ci_script = f'export SHORT_COMMIT={online_commit_sha}\n'
        online_config_mode_version_script = f'export VERSION={online_config_version}\n'
        gitlab_user_name = os.getenv("GITLAB_USER_NAME", default="")
        online_gitlab_user = f'export GITLAB_USER_NAME={gitlab_user_name}\n'

        content = online_commit_ci_script + online_config_mode_version_script + online_gitlab_user
        gen_env_file(content, env_path)
        model_path_list = []
        for key in online_config.keys():
            if "model_path" in key:
                model_path_list.append(online_config[key])
        return model_path_list
    except (FileNotFoundError, toml.TomlDecodeError, IOError, KeyError) as e:
        if isinstance(e, FileNotFoundError):
            feishu_utils.send_feishu_card_dict_message("获取模型路径出错", {"error_message": f"{config_file}文件不存在"},
                                                       "red")
        elif isinstance(e, toml.TomlDecodeError):
            feishu_utils.send_feishu_card_dict_message("获取模型路径出错", {"error_message": f"{config_file}文件不存在"},
                                                       "red")
        elif isinstance(e, IOError):
            feishu_utils.send_feishu_card_dict_message("获取模型路径出错", {"error_message": f"{config_file}文件不存在"},
                                                       "red")
        elif isinstance(e, KeyError):
            feishu_utils.send_feishu_card_dict_message(
                "获取模型路径出错",
                {
                    "error_message": f"{config_file}文件不存在model path"
                },
                "red")

def get_data_path(config_file):
    """从toml配置文件中获取模型路径

    Parameters:
        toml_file - 配置文件路径
    Returns:
        模型文件路径
    """
    try:

        online_config_toml = toml.load(config_file)
        online_config = online_config_toml["config"]
        data_path_list = []
        for key in online_config.keys():
            if "card_play_data" in key:
                data_path_list.append(online_config[key])
        return data_path_list
    except (FileNotFoundError, toml.TomlDecodeError, IOError, KeyError) as e:
        if isinstance(e, FileNotFoundError):
            feishu_utils.send_feishu_card_dict_message("获取数据路径出错", {"error_message": f"{config_file}文件不存在"},
                                                       "red")
        elif isinstance(e, toml.TomlDecodeError):
            feishu_utils.send_feishu_card_dict_message("获取数据路径出错", {"error_message": f"{config_file}文件不存在"},
                                                       "red")
        elif isinstance(e, IOError):
            feishu_utils.send_feishu_card_dict_message("获取数据路径出错", {"error_message": f"{config_file}文件不存在"},
                                                       "red")
        elif isinstance(e, KeyError):
            feishu_utils.send_feishu_card_dict_message(
                "获取数据路径出错",
                {
                    "error_message": f"{config_file}文件不存在data path"
                },
                "red")


def gen_md5_file(mode_path):
    """生成模型md5文件

    Parameters:
        model_path - 模型文件路径
    Returns:
        模型md5文件路径

    """
    md5_content = get_md5_content(mode_path)
    file_name = os.path.basename(mode_path)
    try:
        md5_file_name = file_name[:file_name.index(comma_character)] + ".md5"
        md5_file_path = os.path.curdir + "/" + md5_file_name
        with open(md5_file_path, 'w+', encoding='utf-8') as f:
            f.write(md5_content)
        return md5_file_path
    except IOError:
        feishu_utils.send_feishu_card_dict_message("生成模型md5文件出错", {"error_message": "生成模型md5文件出错"},
                                                   "red")


def get_md5_content(file_path):
    return hashlib.md5(pathlib.Path(file_path).read_bytes()).hexdigest()


def get_all_model_file_paths(dir):
    """
    Parameters:
        dir - 路径
    Returns:
        所有模型文件的去外层目录的路径
    """
    all_model_file_paths = []
    for (dir_path, dir_names, file_names) in os.walk(dir):
        # 去除外层dir目录的文件名 e.g abc/aa.npz -> aa.npz
        file_names = [dir_path.lstrip(dir) + "/" + file_name
                      if dir_path.lstrip(dir) != "" else file_name
                      for file_name in file_names]
        all_model_file_paths.extend(file_names)
    return all_model_file_paths


def _copy_tmp(model_path_list):
    _copy(model_path_list, temp_dir)


def _copy(model_path_list, model_path):
    """
    拷贝模型并生成相应校验文件到临时目录

    Parameters:
        model_path_list - 模型文件搜索路径列表, 支持pattern
                          e.g /test/abc/** | /test/b/*/*.npz
    """
    for file_path in model_path_list:
        files = []
        files.extend(glob.glob(file_path, recursive=True))
        if len(files) == 0:
            feishu_utils.send_feishu_card_dict_message("未能从路径中搜索到模型文件",
                                                       {
                                                           "file_path": file_path,
                                                           "error_message": f"未能从路径{file_path}中搜索到模型文件"
                                                       },
                                                       "red")
        for file in files:
            if not os.path.exists(file):
                feishu_utils.send_feishu_card_dict_message("模型文件不存在",
                                                           {
                                                               "file_path": file,
                                                               "error_message": f"模型文件{file}路径不存在"
                                                           },
                                                           "red")
                return
            md5_content = get_md5_content(file)
            file_name = os.path.basename(file)
            if not os.path.exists(model_path):
                os.makedirs(model_path)
            shutil.copy2(file, model_path)
            logging.info("copy model {} from {} to {}".format(file_name, file, model_path))
            with open(model_path + file_name[:file_name.index(comma_character)] + ".md5", 'w+', encoding='utf-8') as f:
                f.write(md5_content)
            # 模型文件路径信息
            with open(model_path + file_name[:file_name.index(comma_character)] + ".info", 'w+', encoding='utf-8') as f:
                f.write(file)

def _paste(temp_dir):
    """
    从临时目录拷贝模型到cephfs共享目录

    Parameters:
        temp_dir - 临时目录
    """
    temp_dir_all_model_files = get_all_model_file_paths(temp_dir)
    for file_name in temp_dir_all_model_files:
        if not file_name.endswith(".md5") and not file_name.endswith(".info") :
            # 拷贝tmp下的所有模型文件到cephfs
            temp_path = temp_dir + file_name
            if not check_model_info(temp_path):
                continue
            # 从info文件中读取模型的绝对路径
            with open(temp_path[:temp_path.index(comma_character)] + ".info", "r", encoding='UTF-8') as f:
                model_absolute_path = f.read()
            dir_name = os.path.dirname(model_absolute_path)
            if not dir_name.endswith("/"):
                dir_name = dir_name + "/"
            cephfs_path = dir_name + file_name
            if not os.path.exists(dir_name):
                os.makedirs(dir_name)
            shutil.copy2(temp_path, dir_name)
            logging.info("copy model {} from {} to {}".format(file_name, temp_path, cephfs_path))
            # 防止同时部署多实例拷贝模型导致问题
            time.sleep(10)
            cephfs_model_file_md5 = get_md5_content(cephfs_path)
            with open(temp_path[:temp_path.index(comma_character)] + ".md5", "r", encoding='UTF-8') as f:
                temp_model_file_md5 = f.read()
            if cephfs_model_file_md5 != temp_model_file_md5:
                os.remove(cephfs_path)
                feishu_utils.send_feishu_card_dict_message("模型md5校验出错",
                                                            {
                                                                "model_file": file_name,
                                                                "model_path": cephfs_path,
                                                                "error_reason": "md5 check failed, delete model from cephfs",
                                                                "expect_md5": temp_model_file_md5,
                                                                "actual_md5": cephfs_model_file_md5
                                                            },
                                                            "red")


def check_model_info(model_path):
    """
    检查模型文件、md5文件、路径info文件是否存在
    Parameters:
        model_path - 临时目录中模型文件地址
    Return:
        True - 校验成功
        False - 校验失败，发送飞书通知
    """
    model_info_path = model_path[:model_path.index(comma_character)] + ".info"
    model_md5_path = model_path[:model_path.index(comma_character)] + ".md5"
    if not os.path.exists(model_path):
        feishu_utils.send_feishu_card_dict_message("临时目录中模型文件不存在",
                                                   {
                                                       "file_path": model_path,
                                                       "error_message": "模型文件不存在"
                                                   },
                                                   "red")
        return False
    if not os.path.exists(model_info_path):
        feishu_utils.send_feishu_card_dict_message("临时目录中模型info文件不存在",
                                                   {
                                                       "file_path": model_info_path,
                                                       "error_message": "模型md5文件不存在"
                                                   },
                                                   "red")
        return False
    if not os.path.exists(model_md5_path):
        feishu_utils.send_feishu_card_dict_message("临时目录中模型md5文件不存在",
                                                   {
                                                       "file_path": model_md5_path,
                                                       "error_message": "模型info文件不存在"
                                                   },
                                                   "red")
        return False
    return True


if __name__ == "__main__":
    """
    启动脚本command e.g.
    1. 生成docker file 拷贝模型及md5文件至临时目录
    python model_file_copy_paste.py -m generate 
    2. 从临时目录拷贝文件至cephfs
    python model_file_copy_paste.py -m paste |  python model_file_copy_paste.py
    
    脚本参数
    -c | --online_mode_file     可选  配置文件路径（读取model_path配置）      默认配置: ./config/mode.toml
    -t | --temp_dir             可选  临时目录                             默认配置: /tmp/dou/online_models/
    """
    if args.method == "copy":
        _copy(args.model_path_list, "./models/")
    elif args.method == "generate":
        model_path_list = get_model_path("./config/online.toml")
        data_path_list = get_data_path("./config/online.toml")
        if model_path_list:
            # 拷贝模型文件至当前路径
            _copy(model_path_list, "./models/")
        if data_path_list:
            _copy(data_path_list, "./datas/")
    else:
        _paste(args.temp_dir)
