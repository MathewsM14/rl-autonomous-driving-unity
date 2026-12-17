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
MIN_EVAL_EPISODE = 200        # Episodio mínimo antes de guardar best_dqn_spom_model.pth

# Hiperparámetros base (idénticos a train_dqn.py para comparación justa)
BATCH_SIZE = 128
GAMMA = 0.99
LR_START = 2.5e-4
LR_END = 2.5e-5
BUFFER_CAPACITY = 50000
TARGET_UPDATE_STEPS = 2000
EPS_START = 1.0
EPS_END = 0.01
EPS_DECAY = 0.9988

# Hiperparámetros específicos de SPOM_DQN (Doble cabeza + umbral dinámico + PER)
ZETA_MARGIN = 0.08            # Margen de tolerancia sobre el riesgo mínimo seguro
BETA_POL = 60.0               # Factor de polarización para acciones fuera del conjunto seguro
PER_ALPHA = 0.6               # Exponente de priorización por error TD de riesgo Q_h
PER_BETA_IS_START = 0.4       # Exponente inicial de Importance Sampling
PER_BETA_IS_END = 1.0         # Recocido lineal hasta 1.0
PER_EPS = 1e-6                # Constante para evitar prioridad cero

# Tiempo físico de Unity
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


class SPOM_DQN(nn.Module):
    """Red con backbone compartido y doble cabeza: Q_r(s,a) para recompensa y Q_h(s,a) para riesgo SA-REF."""
    def __init__(self, state_dim=7, action_dim=5):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.q_reward_head = nn.Linear(128, action_dim)
        self.q_safety_head = nn.Sequential(
            nn.Linear(128, action_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.q_reward_head(features), self.q_safety_head(features)


def compute_polarized_q(q_r, q_h, zeta_margin=ZETA_MARGIN, beta_pol=BETA_POL):
    """Aplica filtro de seguridad mediante umbral dinámico zeta(s) = min_a' Q_h(s,a') + zeta_margin."""
    zeta_s = q_h.min(dim=1, keepdim=True)[0] + zeta_margin
    excess_risk = torch.clamp(q_h - zeta_s, min=0.0)
    return q_r - beta_pol * excess_risk


class SafetyPrioritizedReplayBuffer:
    """Replay Buffer priorizado según el error TD de la cabeza de seguridad Q_h."""
    def __init__(self, capacity, state_dim=7, alpha=PER_ALPHA, beta_is=PER_BETA_IS_START):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_is = beta_is
        self.pos = 0
        self.size = 0
        self.max_priority = 1.0

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, 1), dtype=np.int64)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.crashes = np.zeros((capacity, 1), dtype=np.float32)
        self.priorities = np.zeros(capacity, dtype=np.float32)

    def push(self, state, action, reward, next_state, crashed):
        self.states[self.pos] = state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_states[self.pos] = next_state
        self.crashes[self.pos] = float(crashed)
        self.priorities[self.pos] = self.max_priority

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        scaled_priorities = self.priorities[:self.size] ** self.alpha
        probs = scaled_priorities / scaled_priorities.sum()

        indices = np.random.choice(self.size, batch_size, p=probs, replace=False)

        weights = (self.size * probs[indices]) ** (-self.beta_is)
        weights /= weights.max()

        return (
            torch.tensor(self.states[indices], dtype=torch.float32, device=device),
            torch.tensor(self.actions[indices], dtype=torch.int64, device=device),
            torch.tensor(self.rewards[indices], dtype=torch.float32, device=device),
            torch.tensor(self.next_states[indices], dtype=torch.float32, device=device),
            torch.tensor(self.crashes[indices], dtype=torch.float32, device=device),
            torch.tensor(weights, dtype=torch.float32, device=device).unsqueeze(1),
            indices
        )

    def update_priorities(self, indices, td_errors):
        new_priorities = np.abs(td_errors) + PER_EPS
        self.priorities[indices] = new_priorities
        self.max_priority = max(self.max_priority, float(new_priorities.max()))

    def __len__(self):
        return self.size


def train():
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    engine_channel = EngineConfigurationChannel()
    env = UnityEnvironment(file_name=ENV_PATH, seed=42, side_channels=[engine_channel], no_graphics=True)
    engine_channel.set_configuration_parameters(time_scale=20.0)

    env.reset()
    behavior_name = list(env.behavior_specs.keys())[0]

    policy_net = SPOM_DQN(7, 5).to(device)
    target_net = SPOM_DQN(7, 5).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=LR_START)
    loss_fn_r = nn.SmoothL1Loss()
    memory = SafetyPrioritizedReplayBuffer(BUFFER_CAPACITY, state_dim=7)

    epsilon = EPS_START
    total_steps = 0

    recent_scores = deque(maxlen=EVAL_WINDOW)
    best_score = (-1.0, -float("inf"), -float("inf"))
    best_episode = -1

    with open("dqn_spom_metrics.csv", mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "episode", "reward", "steps", "sim_time_s",
            "checkpoints", "laps_distance", "lap1_time_s", "lap2_time_s",
            "crashed", "epsilon"
        ])

        try:
            for episode in range(1, NUM_EPISODES + 1):
                progress = episode / NUM_EPISODES
                current_lr = max(LR_END, LR_START - (LR_START - LR_END) * progress)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = current_lr

                memory.beta_is = min(
                    PER_BETA_IS_END,
                    PER_BETA_IS_START + (PER_BETA_IS_END - PER_BETA_IS_START) * progress
                )

                env.reset()
                decision_steps, terminal_steps = env.get_steps(behavior_name)
                state = extract_state_r7(decision_steps.obs)

                episode_reward = 0.0
                steps = 0
                checkpoints = 0
                lap_timestamps = []
                done = False
                truncated = False
                episode_crashed = 0

                while not done and not truncated and steps < SAFETY_MAX_STEPS:
                    if random.random() < epsilon:
                        action = random.randint(0, 4)
                    else:
                        with torch.no_grad():
                            s_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                            q_r, q_h = policy_net(s_tensor)
                            q_pol = compute_polarized_q(q_r, q_h)
                            action = int(q_pol.argmax(dim=1).item())

                    env.set_actions(behavior_name, ActionTuple(discrete=np.array([[action]], dtype=np.int32)))
                    env.step()
                    steps += 1
                    total_steps += 1

                    decision_steps, terminal_steps = env.get_steps(behavior_name)
                    if len(terminal_steps) > 0:
                        reward = float(terminal_steps.reward[0])
                        next_state = extract_state_r7(terminal_steps.obs)
                        crashed = (reward <= -4.5)
                        done = True
                        episode_crashed = 1 if crashed else 0
                    else:
                        reward = float(decision_steps.reward[0])
                        next_state = extract_state_r7(decision_steps.obs)
                        crashed = False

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
                        b_states, b_actions, b_rewards, b_next_states, b_crashes, b_weights, indices = memory.sample(BATCH_SIZE)

                        q_r_all, q_h_all = policy_net(b_states)
                        q_r_vals = q_r_all.gather(1, b_actions)
                        q_h_vals = q_h_all.gather(1, b_actions)

                        with torch.no_grad():
                            next_q_r, next_q_h = target_net(b_next_states)
                            next_q_pol = compute_polarized_q(next_q_r, next_q_h)
                            best_next_actions = next_q_pol.argmax(dim=1, keepdim=True)

                            max_next_q_r = next_q_r.gather(1, best_next_actions)
                            target_q_r = b_rewards + GAMMA * max_next_q_r * (1.0 - b_crashes)

                            min_next_q_h = next_q_h.min(dim=1, keepdim=True)[0]
                            target_q_h = torch.maximum(
                                b_crashes,
                                GAMMA * min_next_q_h * (1.0 - b_crashes)
                            )

                        h_td_errors = (target_q_h - q_h_vals).detach().cpu().numpy().flatten()
                        loss_r = loss_fn_r(q_r_vals, target_q_r)
                        loss_h = (b_weights * (q_h_vals - target_q_h) ** 2).mean()
                        total_loss = loss_r + loss_h

                        optimizer.zero_grad()
                        total_loss.backward()
                        torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
                        optimizer.step()

                        memory.update_priorities(indices, h_td_errors)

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
                        torch.save(policy_net.state_dict(), "best_dqn_spom_model.pth")

                writer.writerow([
                    episode, round(episode_reward, 3), steps, sim_time_s,
                    checkpoints, laps_distance, lap1_time_s, lap2_time_s,
                    episode_crashed, round(epsilon, 4)
                ])

                if episode % 50 == 0:
                    f.flush()

                if episode % 10 == 0:
                    print(
                        f"[SPOM-DQN-{device}] Ep {episode}/{NUM_EPISODES} | Recomp: {episode_reward:.2f} | "
                        f"Ckpts: {checkpoints}/{MAX_CHECKPOINTS} ({laps_distance:.2f}v) | "
                        f"Choque: {episode_crashed} | Pasos: {steps} ({sim_time_s:.1f}s) | "
                        f"Eps: {epsilon:.3f} | LR: {current_lr:.1e} | Mejor Ep: {best_episode}"
                    )

        finally:
            f.flush()
            if best_episode == -1:
                torch.save(policy_net.state_dict(), "best_dqn_spom_model.pth")
            torch.save(policy_net.state_dict(), "dqn_spom_model.pth")
            env.close()
            print(
                f"Entrenamiento SPOM-DQN finalizado. Mejor modelo Ep {best_episode} "
                f"(Ckpts: {best_score[0]:.1f} | Recomp: {best_score[1]:.2f} | Pasos: {-best_score[2]:.1f})"
            )


if __name__ == "__main__":
    train()