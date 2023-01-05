FROM registry.inspir.ai:5000/drill_venus:2.1.15

COPY requirements.txt /root/requirements.txt
RUN /root/miniconda3/bin/pip install -r /root/requirements.txt

COPY config /root/config
COPY src /root/src
COPY infra /root/infra
COPY online_db_deploy.sh /root/online_db_deploy.sh

RUN chmod +x /root/online_db_deploy.sh
WORKDIR /root