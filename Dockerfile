FROM registry.inspir.ai:5000/drill_venus:2.1.20

COPY requirements.txt /root/requirements.txt
RUN /root/miniconda3/bin/pip install -r /root/requirements.txt
# download rlcard data
RUN /root/miniconda3/bin/python -c "from rlcard.games.doudizhu.utils import CARD_TYPE"

COPY config /root/config
COPY src /root/src
COPY infra /root/infra
COPY online_deploy.sh /root/online_deploy.sh

# 拷贝模型文件,md5文件,文件路径信息到临时目录
COPY models/* /root/models/

# 拷贝数据文件,md5文件，文件路径信息到临时目录
COPY datas/* /root/datas/

RUN chmod +x /root/online_deploy.sh
WORKDIR /root