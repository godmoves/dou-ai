import random
from queue import Queue

from ai.actions import output2action
from ai.features import obs2input
from ai.rewards import obs2reward_done
from configs import config
from envs.sim_env import SimEnv
from main.replay_buffer import ReplayBuffer
from utils import const


def loop(input_Q: Queue, output_Q: Queue, replay_buffer: ReplayBuffer, env=None):
    if env is None:
        env = SimEnv()

    obs = None
    cache = {}
    done = True
    evaluation = False
    while True:
        if done:
            evaluation = bool(random.random() < config.exp_config.evaluation_rate)
            obs = env.reset(evaluation)

        if config.online:
            assert not cache, "It hasn't been implemented to load cache for online mode."

        # preprocess
        agent2input = obs2input(obs, cache)
        input_Q.put({agent: {const.obs: _input, const.model: const.model} for agent, _input in agent2input.items()})

        # postprocess
        agent2output = {}
        for _ in agent2input:
            agent, output = output_Q.get()
            agent2output[agent] = output

        # env.step
        action, agent2post = output2action(obs, agent2output, cache)
        next_obs = env.step(*action)

        # reward and done
        agent2reward, agent2done = obs2reward_done(next_obs, cache)

        # save data
        if not config.online and not evaluation:
            replay_buffer.put_item(agent2input, new_transition=True)
            replay_buffer.put_item(agent2output)
            replay_buffer.put_item(agent2post)
            replay_buffer.put_item(agent2reward)
            replay_buffer.put_item(agent2done)

        # update
        obs = next_obs
        done = all(agent2done.values())
