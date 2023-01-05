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

cd src
export PYTHONPATH=.
gunicorn "server.database:app" -w 4 -b 0.0.0.0:8000
