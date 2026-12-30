"""Actor and critic networks for TD3."""
import torch
import torch.nn as nn


def mlp(sizes, out_act=None):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """pi_theta(s) -> action in [-1, 1]^act_dim (tanh output)."""

    def __init__(self, obs_dim, act_dim, hidden=(400, 300), last_layer_init=3e-3):
        super().__init__()
        self.net = mlp([obs_dim, *hidden, act_dim], nn.Tanh())
        last = self.net[-2]
        nn.init.uniform_(last.weight, -last_layer_init, last_layer_init)
        nn.init.uniform_(last.bias, -last_layer_init, last_layer_init)

    def forward(self, obs):
        return self.net(obs)


class Critic(nn.Module):
    """Two independent Q networks (the 'twin' in TD3): Q_i(s, u) -> scalar."""

    def __init__(self, obs_dim, act_dim, hidden=(400, 300)):
        super().__init__()
        self.q1 = mlp([obs_dim + act_dim, *hidden, 1])
        self.q2 = mlp([obs_dim + act_dim, *hidden, 1])

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)

    def q1_only(self, obs, act):
        return self.q1(torch.cat([obs, act], dim=-1))
