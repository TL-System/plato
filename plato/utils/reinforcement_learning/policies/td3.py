"""
Reference:

https://github.com/AntoineTheb/RNN-RL
"""

import copy
import random
from typing import cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from plato.config import Config
from plato.utils.reinforcement_learning.policies import base


def _pad_states(state, action_dim):
    """Pad variable client sequences without modifying the sampled transitions."""
    sequences = list(state)
    lengths = [len(sequence) for sequence in sequences]
    if not lengths or any(length <= 0 or length > action_dim for length in lengths):
        raise ValueError(
            "RL client sequence length must be within the action dimension."
        )
    padded = pad_sequence(sequences, batch_first=True)
    padded = F.pad(padded, (0, 0, 0, action_dim - padded.shape[1]))
    return padded, lengths


def _sequence_mean(values, lengths):
    """Average each transition over its real clients, excluding padding."""
    positions = torch.arange(values.shape[1], device=values.device)[None, :]
    counts = torch.as_tensor(lengths, device=values.device)
    mask = (positions < counts[:, None]).unsqueeze(-1)
    return (values * mask).sum(dim=1) / counts[:, None]


class RNNReplayMemory:
    def __init__(self, state_dim, action_dim, hidden_size, capacity, seed):
        random.seed(seed)
        self.device = Config().device()
        self.capacity = int(capacity)
        self.ptr = 0
        self.size = 0

        self.h = np.zeros((self.capacity, hidden_size))
        self.nh = np.zeros((self.capacity, hidden_size))
        self.c = np.zeros((self.capacity, hidden_size))
        self.nc = np.zeros((self.capacity, hidden_size))
        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            self.state = [0] * self.capacity
            self.action = [0] * self.capacity
            self.reward = [0] * self.capacity
            self.next_state = [0] * self.capacity
            self.done = [0] * self.capacity
        else:
            self.state = np.zeros((self.capacity, state_dim))
            self.action = np.zeros((self.capacity, action_dim))
            self.reward = np.zeros((self.capacity, 1))
            self.next_state = np.zeros((self.capacity, state_dim))
            self.done = np.zeros((self.capacity, 1))

    def push(self, data):
        self.state[self.ptr] = data[0]
        self.action[self.ptr] = data[1]
        self.reward[self.ptr] = data[2]
        self.next_state[self.ptr] = data[3]
        self.done[self.ptr] = data[4]

        self.h[self.ptr] = data[5].detach().cpu()
        self.c[self.ptr] = data[6].detach().cpu()
        self.nh[self.ptr] = data[7].detach().cpu()
        self.nc[self.ptr] = data[8].detach().cpu()

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self):
        ind = np.random.randint(0, self.size, size=int(Config().algorithm.batch_size))

        h = torch.tensor(
            self.h[ind][None, ...], requires_grad=True, dtype=torch.float
        ).to(self.device)
        c = torch.tensor(
            self.c[ind][None, ...], requires_grad=True, dtype=torch.float
        ).to(self.device)
        nh = torch.tensor(
            self.nh[ind][None, ...], requires_grad=True, dtype=torch.float
        ).to(self.device)
        nc = torch.tensor(
            self.nc[ind][None, ...], requires_grad=True, dtype=torch.float
        ).to(self.device)

        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            state = [torch.FloatTensor(self.state[i]).to(self.device) for i in ind]
            action = [torch.FloatTensor(self.action[i]).to(self.device) for i in ind]
            reward = [self.reward[i] for i in ind]
            next_state = [
                torch.FloatTensor(self.next_state[i]).to(self.device) for i in ind
            ]
            done = [self.done[i] for i in ind]
        else:
            state_store = cast(np.ndarray, self.state)
            action_store = cast(np.ndarray, self.action)
            reward_store = cast(np.ndarray, self.reward)
            next_state_store = cast(np.ndarray, self.next_state)
            done_store = cast(np.ndarray, self.done)

            state = torch.FloatTensor(state_store[ind][:, None, :]).to(self.device)
            action = torch.FloatTensor(action_store[ind][:, None, :]).to(self.device)
            reward = torch.FloatTensor(reward_store[ind][:, None, :]).to(self.device)
            next_state = torch.FloatTensor(next_state_store[ind][:, None, :]).to(
                self.device
            )
            done = torch.FloatTensor(done_store[ind][:, None, :]).to(self.device)

        return state, action, reward, next_state, done, h, c, nh, nc

    def __len__(self):
        return self.size


class TD3Actor(base.Actor):
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__(state_dim, action_dim, max_action)

    def forward(self, x, hidden=None):
        x = F.relu(self.l1(x))
        x = F.relu(self.l2(x))
        x = self.max_action * torch.tanh(self.l3(x))
        # Normalize/Scaling aggregation weights so that the sum is 1
        x += 1  # [-1, 1] -> [0, 2]
        x = x / x.sum(dim=-1, keepdim=True)
        return x


class TD3Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        # Q1 architecture
        self.l1 = nn.Linear(state_dim + action_dim, 400)
        self.l2 = nn.Linear(400, 300)
        self.l3 = nn.Linear(300, 1)

        # Q2 architecture
        self.l4 = nn.Linear(state_dim + action_dim, 400)
        self.l5 = nn.Linear(400, 300)
        self.l6 = nn.Linear(300, 1)

    def forward(self, state, action, hidden1=None, hidden2=None):
        sa = torch.cat([state, action], 1)
        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = self.l3(q1)
        q2 = F.relu(self.l4(sa))
        q2 = F.relu(self.l5(q2))
        q2 = self.l6(q2)
        return q1, q2

    def Q1(self, state, action, hidden=None):
        sa = torch.cat([state, action], 1)
        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = self.l3(q1)
        return q1


def _run_lstm(layer: nn.LSTM, inputs, hidden):
    layer.flatten_parameters()
    if not torch.is_grad_enabled() and layer.weight_ih_l0.is_cpu:
        batch_size = (
            inputs.size(0) if torch.is_tensor(inputs) else inputs.batch_sizes[0]
        )
        if batch_size == 1:
            # PyTorch 2.16's oneDNN LSTM fails on single-sample Arm CPU inference.
            with torch.backends.mkldnn.flags(enabled=False, allow_tf32=None):
                return layer(inputs, hidden)
    return layer(inputs, hidden)


class RNNActor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size, max_action):
        super().__init__()
        self.action_dim = action_dim
        self.max_action = max_action

        self.l1 = nn.LSTM(state_dim, hidden_size, batch_first=True)
        self.l2 = nn.Linear(hidden_size, hidden_size)
        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            self.l3 = nn.Linear(hidden_size, 1)
        else:
            self.l3 = nn.Linear(hidden_size, action_dim)

    def forward(self, state, hidden=None):
        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            padded, lens = _pad_states(state, self.action_dim)
            state = pack_padded_sequence(
                padded, lengths=lens, batch_first=True, enforce_sorted=False
            )
        a, h = _run_lstm(self.l1, state, hidden)

        # mini-batch update
        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            a, _ = pad_packed_sequence(
                a, batch_first=True, total_length=self.action_dim
            )

        a = F.relu(self.l2(a))
        a = self.max_action * torch.tanh(self.l3(a))

        # Normalize/Scaling aggregation weights so that the sum is 1
        a += 1  # [-1, 1] -> [0, 2]
        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            positions = torch.arange(a.shape[1], device=a.device)[None, :]
            lengths = torch.as_tensor(lens, device=a.device)
            a = a * (positions < lengths[:, None]).unsqueeze(-1)
            a = a / a.sum(dim=(1, 2), keepdim=True)
        else:
            a = a / a.sum(dim=-1, keepdim=True)

        return a, h


class RNNCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size):
        super().__init__()
        self.action_dim = action_dim

        # Q1 architecture
        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            self.l1 = nn.LSTM(state_dim + 1, hidden_size, batch_first=True)
        else:
            self.l1 = nn.LSTM(state_dim + action_dim, hidden_size, batch_first=True)
        self.l2 = nn.Linear(hidden_size, hidden_size)
        self.l3 = nn.Linear(hidden_size, 1)

        # Q2 architecture
        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            self.l4 = nn.LSTM(state_dim + 1, hidden_size, batch_first=True)
        else:
            self.l4 = nn.LSTM(state_dim + action_dim, hidden_size, batch_first=True)
        self.l5 = nn.Linear(hidden_size, hidden_size)
        self.l6 = nn.Linear(hidden_size, 1)

    def forward(self, state, action, hidden1, hidden2):
        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            state, lens = _pad_states(state, self.action_dim)
            action = F.pad(action, (0, 0, 0, self.action_dim - action.shape[1]))
        sa = torch.cat([state, action], -1)

        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            sa = pack_padded_sequence(
                sa, lengths=lens, batch_first=True, enforce_sorted=False
            )
        q1, _ = _run_lstm(self.l1, sa, hidden1)
        q2, _ = _run_lstm(self.l4, sa, hidden2)

        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            q1, _ = pad_packed_sequence(
                q1, batch_first=True, total_length=self.action_dim
            )
            q2, _ = pad_packed_sequence(
                q2, batch_first=True, total_length=self.action_dim
            )

        q1 = F.relu(self.l2(q1))
        q1 = self.l3(q1)

        q2 = F.relu(self.l5(q2))
        q2 = self.l6(q2)
        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            q1, q2 = _sequence_mean(q1, lens), _sequence_mean(q2, lens)
        else:
            q1 = q1.mean(dim=1)
            q2 = q2.mean(dim=1)

        return q1, q2

    def Q1(self, state, action, hidden1):
        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            state, lens = _pad_states(state, self.action_dim)
            action = F.pad(action, (0, 0, 0, self.action_dim - action.shape[1]))

        sa = torch.cat([state, action], -1)

        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            sa = pack_padded_sequence(
                sa, lengths=lens, batch_first=True, enforce_sorted=False
            )
        q1, _ = _run_lstm(self.l1, sa, hidden1)

        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            q1, _ = pad_packed_sequence(
                q1, batch_first=True, total_length=self.action_dim
            )

        q1 = F.relu(self.l2(q1))
        q1 = self.l3(q1)
        if hasattr(Config().server, "synchronous") and not Config().server.synchronous:
            q1 = _sequence_mean(q1, lens)
        else:
            q1 = q1.mean(dim=1)

        return q1


class Policy(base.Policy):
    def __init__(self, state_dim, action_dim):
        super().__init__(state_dim, action_dim)

        # Initialize NNs
        if Config().algorithm.recurrent_actor:
            self.actor = RNNActor(
                state_dim, action_dim, Config().algorithm.hidden_size, self.max_action
            ).to(self.device)
            self.critic = RNNCritic(
                state_dim, action_dim, Config().algorithm.hidden_size
            ).to(self.device)
        else:
            self.actor = TD3Actor(state_dim, action_dim, self.max_action).to(
                self.device
            )
            self.critic = TD3Critic(state_dim, action_dim).to(self.device)

        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=Config().algorithm.learning_rate
        )

        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=Config().algorithm.learning_rate
        )

        # Initialize replay memory
        if Config().algorithm.recurrent_actor:
            self.replay_buffer = RNNReplayMemory(
                state_dim,
                action_dim,
                Config().algorithm.hidden_size,
                Config().algorithm.replay_size,
                Config().algorithm.replay_seed,
            )

        else:
            self.replay_buffer = base.ReplayMemory(
                state_dim,
                action_dim,
                Config().algorithm.replay_size,
                Config().algorithm.replay_seed,
            )

        self.policy_noise = Config().algorithm.policy_noise * self.max_action
        self.noise_clip = Config().algorithm.noise_clip * self.max_action

    def get_initial_states(self):
        h_0, c_0 = None, None
        if Config().algorithm.recurrent_actor:
            num_layers = int(getattr(self.actor.l1, "num_layers", 1))
            hidden_size = int(getattr(self.actor.l1, "hidden_size", 1))
            h_0 = torch.zeros(
                num_layers,
                1,
                hidden_size,
                dtype=torch.float32,
            )
            # h_0 = h_0.to(self.device)

            c_0 = torch.zeros(
                num_layers,
                1,
                hidden_size,
                dtype=torch.float32,
            )
            # c_0 = c_0.to(self.device)
        return (h_0, c_0)

    def select_action(self, state, hidden=None, test=False):
        """Select action from policy."""
        if Config().algorithm.recurrent_actor:
            if (
                hasattr(Config().server, "synchronous")
                and not Config().server.synchronous
            ):
                state = torch.FloatTensor(state).to(self.device).unsqueeze(0)
            else:
                state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)[
                    :, None, :
                ]
            # state = torch.FloatTensor(state).to(self.device).unsqueeze(0)
            action, hidden = self.actor(state, hidden)
            return action.cpu().data.numpy().flatten(), hidden
        else:
            state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
            action = self.actor(state)
            return action.cpu().data.numpy().flatten()

    def update(self):
        """Update policy."""
        self.total_it += 1

        # Sample replay buffer
        if Config().algorithm.recurrent_actor:
            state, action, reward, next_state, done, h, c, nh, nc = (
                self.replay_buffer.sample()
            )
            if (
                hasattr(Config().server, "synchronous")
                and not Config().server.synchronous
            ):
                # Pad variable actions
                action = pad_sequence(action, batch_first=True)
                action_dim = cast(RNNActor, self.actor).action_dim
                action = F.pad(action, (0, 0, 0, action_dim - action.shape[1]))
            reward = torch.as_tensor(
                reward, dtype=torch.float32, device=self.device
            ).reshape(-1, 1)
            done = torch.as_tensor(
                done, dtype=torch.float32, device=self.device
            ).reshape(-1, 1)
            hidden = (h, c)
            next_hidden = (nh, nc)
        else:
            state, action, reward, next_state, done = self.replay_buffer.sample()
            state = torch.FloatTensor(state).to(self.device)
            action = torch.FloatTensor(action).to(self.device)
            reward = torch.FloatTensor(reward).to(self.device)
            next_state = torch.FloatTensor(next_state).to(self.device)
            done = torch.FloatTensor(done).to(self.device)
            hidden, next_hidden = (None, None), (None, None)

        with torch.no_grad():
            # Select action according to policy and add clipped noise
            noise = (torch.randn_like(action) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )

            actor_output = self.actor_target(next_state, next_hidden)
            if Config().algorithm.recurrent_actor:
                actor_output = actor_output[0]
            next_action = (actor_output + noise).clamp(
                -self.max_action, self.max_action
            )

            # Compute the target Q value
            target_Q1, target_Q2 = self.critic_target(
                next_state, next_action, next_hidden, next_hidden
            )
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + (1 - done) * Config().algorithm.gamma * target_Q

        # Get current Q estimates
        current_Q1, current_Q2 = self.critic(state, action, hidden, hidden)

        # Compute critic loss
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(
            current_Q2, target_Q
        )

        # Optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss = critic_loss

        # Delayed policy updates
        if self.total_it % Config().algorithm.policy_freq == 0:
            # Compute actor loss
            if Config().algorithm.recurrent_actor:
                critic_module = cast(RNNCritic, self.critic)
                actor_output, _ = self.actor(state, hidden)
                actor_loss = -critic_module.Q1(state, actor_output, hidden).mean()
            else:
                critic_module = cast(TD3Critic, self.critic)
                actor_loss = -critic_module.Q1(
                    state, self.actor(state, hidden), hidden
                ).mean()

            # Optimize the actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # Update the frozen target models
            for param, target_param in zip(
                self.critic.parameters(), self.critic_target.parameters()
            ):
                target_param.data.copy_(
                    Config().algorithm.tau * param.data
                    + (1 - Config().algorithm.tau) * target_param.data
                )

            for param, target_param in zip(
                self.actor.parameters(), self.actor_target.parameters()
            ):
                target_param.data.copy_(
                    Config().algorithm.tau * param.data
                    + (1 - Config().algorithm.tau) * target_param.data
                )

        return critic_loss.item(), actor_loss.item()
