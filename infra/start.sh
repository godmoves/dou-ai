#!/bin/sh
while getopts ":g:c:s:" opt
do
    case $opt in
        g)
          gpus=$OPTARG
          ;;
        c)
          cpus=$OPTARG
          ;;
        s)
          master_script_path=$OPTARG
          ;;
        ?)
          echo "未知参数"
          exit 1;;
    esac
done

if [ ! $cpus ];then
  cd src; python train.py --gpus ${gpus}
else
  cd src; python train.py --gpus ${gpus} --cpus ${cpus}
fi
