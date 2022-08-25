from utils.flow_utils import flow
from utils.math_utils import squeeze
from utils.math_utils import to_batch
from utils.math_utils import unsqueeze


def flow_run(model: flow.Model, env: flow.Environment, trajectory_num=1, fragment_size=float("inf")):
    agent2obs = {}
    agent2fragments = {}

    while True:
        if not agent2obs:
            trajectory_num -= 1
            if trajectory_num < 0:
                return
            env.reset()
            agent2obs = env.observe()

        for agent_name, obs_dict in agent2obs.items():
            fragments = agent2fragments.setdefault(agent_name, [])
            obs = obs_dict["obs"]
            batch_states = unsqueeze(obs)
            model.setstate_predict(model.__getstate__())
            outputs = model.predict(batch_states)
            outputs = squeeze(outputs)
            post_outputs = env.step(agent_name, outputs)
            fragments.append([obs, outputs, post_outputs])
        agent2obs = env.observe()

        for agent_name, fragments in agent2fragments.items():
            if len(fragments) == fragment_size or not agent2obs:
                env.enhance_fragment(agent_name, fragments)
                if fragments:
                    piece = [to_batch(_) for _ in zip(*fragments)]
                    model.setstate_learn(model.__getstate__())
                    model.learn(piece)
                fragments.clear()
