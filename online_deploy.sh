#!/bin/bash
export PS1=PS1
echo "start set env params"
echo "export is_on_aliyun=${is_on_aliyun}" >> $HOME/.bashrc
echo "export is_test=${is_test}" >> $HOME/.bashrc
echo "export LD_PRELOAD=/usr/local/lib/libjemalloc.so" >> $HOME/.bashrc
echo "export PYTHONPATH=/opt/flow/build/output/python:." >> $HOME/.bashrc
echo "end set env params"

source $HOME/.bashrc
service ssh start
echo "current project path"
pwd

echo "ls project content"
ls -ll

echo "get python version"
/root/miniconda3/bin/python -V

echo "copy model path"
/root/miniconda3/bin/python infra/online_deploy_utils.py -t /root/models/

echo "copy data path"
/root/miniconda3/bin/python infra/online_deploy_utils.py -t /root/datas/

cd src
export PYTHONPATH=.
rm -rf /root/multiproc-tmp
mkdir /root/multiproc-tmp
export PROMETHEUS_MULTIPROC_DIR=/root/multiproc-tmp
gunicorn -c server/gunicorn_conf.py -w 4 server.run:app -b 0.0.0.0:5001 --timeout=120
