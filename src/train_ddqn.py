import csv
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

ENV_PATH = "./Build_Car/ProyectoCarroIA.exe"
NUM_EPISODES = 5000
CHECKPOINTS_PER_LAP = 12
MAX_CHECKPOINTS = 26          # 2 vueltas completas (24) + 2 checkpoints
SAFETY_MAX_STEPS = 1500       # Seguro anti-bucle (150s simulados)
EVAL_WINDOW = 50              # Ventana móvil para evaluar y guardar el mejor modelo
MIN_EVAL_EPISODE = 200        # Episodio mínimo antes de guardar best_ddqn_model.pth

BATCH_SIZE = 128
GAMMA = 0.99
LR_START = 2.5e-4
LR_END = 2.5e-5
BUFFER_CAPACITY = 50000
TARGET_UPDATE_STEPS = 2000
EPS_START = 1.0
EPS_END = 0.01
EPS_DECAY = 0.9988

# Tiempo físico de Unity (ajustar DECISION_PERIOD según tu componente Decision Requester)
FIXED_DELTA_TIME = 0.02
DECISION_PERIOD = 5
STEP_DURATION_S = FIXED_DELTA_TIME * DECISION_PERIOD

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_state_r7(obs_list):
    ray_distances, kinematics = None, None
    for obs in obs_list:
        flat = obs.flatten()
        if flat.shape[0] == 15:
            ray_distances = flat[2::3]
        elif flat.shape[0] == 2:
            kinematics = flat
    return np.concatenate([ray_distances, kinematics]).astype(np.float32)


class DDQN(nn.Module):
    def __init__(self, state_dim=7, action_dim=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, crashed):
        self.buffer.append((state, action, reward, next_state, crashed))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, crashes = zip(*batch)
        return (
            torch.tensor(np.array(states), dtype=torch.float32, device=device),
            torch.tensor(actions, dtype=torch.int64, device=device).unsqueeze(1),
            torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1),
            torch.tensor(np.array(next_states), dtype=torch.float32, device=device),
            torch.tensor(crashes, dtype=torch.float32, device=device).unsqueeze(1),
        )

    def __len__(self):
        return len(self.buffer)


def train():
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    engine_channel = EngineConfigurationChannel()
    env = UnityEnvironment(file_name=ENV_PATH, seed=42, side_channels=[engine_channel], no_graphics=True)
    engine_channel.set_configuration_parameters(time_scale=20.0)

    env.reset()
    behavior_name = list(env.behavior_specs.keys())[0]

    policy_net = DDQN(7, 5).to(device)
    target_net = DDQN(7, 5).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=LR_START)
    loss_fn = nn.SmoothL1Loss()
    memory = ReplayBuffer(BUFFER_CAPACITY)

    epsilon = EPS_START
    total_steps = 0

    recent_scores = deque(maxlen=EVAL_WINDOW)
    best_score = (-1.0, -float("inf"), -float("inf"))
    best_episode = -1

    with open("ddqn_metrics.csv", mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "episode", "reward", "steps", "sim_time_s",
            "checkpoints", "laps_distance", "lap1_time_s", "lap2_time_s", "epsilon"
        ])

        try:
            for episode in range(1, NUM_EPISODES + 1):
                current_lr = max(LR_END, LR_START * (1.0 - episode / NUM_EPISODES))
                for param_group in optimizer.param_groups:
                    param_group["lr"] = current_lr

                env.reset()
                decision_steps, terminal_steps = env.get_steps(behavior_name)
                state = extract_state_r7(decision_steps.obs)

                episode_reward = 0.0
                steps = 0
                checkpoints = 0
                lap_timestamps = []
                done = False
                truncated = False

                while not done and not truncated and steps < SAFETY_MAX_STEPS:
                    if random.random() < epsilon:
                        action = random.randint(0, 4)
                    else:
                        with torch.no_grad():
                            s_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                            action = int(policy_net(s_tensor).argmax(dim=1).item())

                    env.set_actions(behavior_name, ActionTuple(discrete=np.array([[action]], dtype=np.int32)))
                    env.step()
                    steps += 1
                    total_steps += 1

                    decision_steps, terminal_steps = env.get_steps(behavior_name)
                    if len(terminal_steps) > 0:
                        reward = float(terminal_steps.reward[0])
                        next_state = extract_state_r7(terminal_steps.obs)
                        crashed = True
                        done = True
                    else:
                        reward = float(decision_steps.reward[0])
                        next_state = extract_state_r7(decision_steps.obs)
                        crashed = False

                        # Detección de checkpoints (+5.0) y vuelta completa (+20.0)
                        if reward >= 18.0:
                            checkpoints += 1
                            lap_timestamps.append(round(steps * STEP_DURATION_S, 2))
                        elif reward >= 4.0:
                            checkpoints += 1
                            if checkpoints % CHECKPOINTS_PER_LAP == 0:
                                lap_timestamps.append(round(steps * STEP_DURATION_S, 2))

                        if checkpoints >= MAX_CHECKPOINTS:
                            truncated = True

                    memory.push(state, action, reward, next_state, crashed)
                    state = next_state
                    episode_reward += reward

                    if len(memory) >= BATCH_SIZE and total_steps % 4 == 0:
                        b_states, b_actions, b_rewards, b_next_states, b_crashes = memory.sample(BATCH_SIZE)

                        q_values = policy_net(b_states).gather(1, b_actions)
                        with torch.no_grad():
                            # Double DQN: selección con policy_net, evaluación con target_net
                            best_next_actions = policy_net(b_next_states).argmax(dim=1, keepdim=True)
                            max_next_q = target_net(b_next_states).gather(1, best_next_actions)
                            target_q = b_rewards + GAMMA * max_next_q * (1.0 - b_crashes)

                        loss = loss_fn(q_values, target_q)
                        optimizer.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
                        optimizer.step()

                    if total_steps % TARGET_UPDATE_STEPS == 0:
                        target_net.load_state_dict(policy_net.state_dict())

                laps_distance = round(checkpoints / CHECKPOINTS_PER_LAP, 2)
                sim_time_s = round(steps * STEP_DURATION_S, 2)
                lap1_time_s = lap_timestamps[0] if len(lap_timestamps) >= 1 else -1.0
                lap2_time_s = round(lap_timestamps[1] - lap_timestamps[0], 2) if len(lap_timestamps) >= 2 else -1.0
                epsilon = max(EPS_END, epsilon * EPS_DECAY)

                recent_scores.append((checkpoints, episode_reward, -steps))
                if episode >= MIN_EVAL_EPISODE and len(recent_scores) == EVAL_WINDOW:
                    avg_ckpts = float(np.mean([s[0] for s in recent_scores]))
                    avg_reward = float(np.mean([s[1] for s in recent_scores]))
                    avg_neg_steps = float(np.mean([s[2] for s in recent_scores]))
                    current_score = (round(avg_ckpts, 3), round(avg_reward, 3), round(avg_neg_steps, 3))

                    if current_score > best_score:
                        best_score = current_score
                        best_episode = episode
                        torch.save(policy_net.state_dict(), "best_ddqn_model.pth")

                writer.writerow([
                    episode, round(episode_reward, 3), steps, sim_time_s,
                    checkpoints, laps_distance, lap1_time_s, lap2_time_s, round(epsilon, 4)
                ])

                if episode % 50 == 0:
                    f.flush()

                if episode % 10 == 0:
                    print(
                        f"[DDQN-{device}] Ep {episode}/{NUM_EPISODES} | Recomp: {episode_reward:.2f} | "
                        f"Ckpts: {checkpoints}/{MAX_CHECKPOINTS} ({laps_distance:.2f}v) | "
                        f"Pasos: {steps} ({sim_time_s:.1f}s) | Eps: {epsilon:.3f} | LR: {current_lr:.1e} | Mejor Ep: {best_episode}"
                    )

        finally:
            f.flush()
            if best_episode == -1:
                torch.save(policy_net.state_dict(), "best_ddqn_model.pth")
            torch.save(policy_net.state_dict(), "ddqn_model.pth")
            env.close()
            print(
                f"Entrenamiento finalizado. Mejor modelo Ep {best_episode} "
                f"(Ckpts: {best_score[0]:.1f} | Recomp: {best_score[1]:.2f} | Pasos: {-best_score[2]:.1f})"
            )


if __name__ == "__main__":
    train()