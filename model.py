import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh()
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.v  = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, obs):
        x = self.net(obs)
        mu = self.mu(x)
        v  = self.v(x).squeeze(-1)
        std = torch.exp(self.log_std).clamp(1e-3, 10.0)
        return mu, std, v

def tanh_normal_sample(mu, std):
    dist = torch.distributions.Normal(mu, std)
    z = dist.rsample()
    a = torch.tanh(z)
    logp = dist.log_prob(z).sum(-1) - torch.log(1 - a.pow(2) + 1e-6).sum(-1)
    return a, logp

def tanh_normal_logprob(mu, std, a):
    atanh = 0.5 * (torch.log1p(a + 1e-6) - torch.log1p(-a + 1e-6))
    dist = torch.distributions.Normal(mu, std)
    logp = dist.log_prob(atanh).sum(-1) - torch.log(1 - a.pow(2) + 1e-6).sum(-1)
    return logp

@torch.no_grad()
def policy_act(model, obs, deterministic=False):
    mu, std, v = model(obs)
    if deterministic:
        a = torch.tanh(mu)
        logp = tanh_normal_logprob(mu, std, a)
    else:
        a, logp = tanh_normal_sample(mu, std)
    return a, logp, v

def compute_gae(rews, dones, vals, last_val, gamma=0.99, lam=0.95):
    T = len(rews)
    adv = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        nonterminal = 1.0 - dones[t]
        next_val = last_val if t == T - 1 else vals[t + 1]
        delta = rews[t] + gamma * next_val * nonterminal - vals[t]
        last_gae = delta + gamma * lam * nonterminal * last_gae
        adv[t] = last_gae
    ret = adv + vals
    return adv, ret