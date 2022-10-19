FROM registry.inspir.ai:5000/drill_venus:2.1.20

COPY requirements.txt /root/requirements.txt
RUN /root/miniconda3/bin/pip install -r /root/requirements.txt

# download rlcard data
RUN /root/miniconda3/bin/python -c "from rlcard.games.doudizhu.utils import CARD_TYPE"