from __future__ import annotations

from .models import DQN


def run_episode(agent: DQN, features, labels, rewards, *, shuffle, report=None):
    agent.policy_net.train()
    agent.policy_net.ae_lstm.eval()
    order = list(range(len(labels)))
    if shuffle:
        agent.rng.shuffle(order)

    def state_at(pos):
        if pos == len(order):
            return None
        index = order[pos]
        return features[index : index + 1].to(agent.config.runtime.device, copy=True)

    state = state_at(0)
    loss_sum = reward_sum = 0.0
    initial_updates = agent.updates
    for pos, index in enumerate(order):
        label = labels[index]
        epsilon = agent.epsilon
        action = agent.choose_action(state)
        next_state = state_at(pos + 1)
        reward = rewards[label] if action == label else -rewards[label]
        if action == label and next_state is None:
            reward += agent.config.dqn.reward_plus
        loss = agent.observe(state, action, next_state, reward)
        if loss is not None:
            loss_sum += loss
            if report is not None:
                report("loss_step", loss, agent.global_step)
                report("epsilon_step", epsilon, agent.global_step)
        reward_sum += reward
        state = next_state
    agent.policy_net.eval()
    updates = agent.updates - initial_updates
    return (loss_sum / updates if updates else None), reward_sum
