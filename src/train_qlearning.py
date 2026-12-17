import csv
from collections import deque
import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

ENV_PATH = "./Build_Car/ProyectoCarroIA.exe"
NUM_EPISODES = 5000
CHECKPOINTS_PER_LAP = 12
MAX_CHECKPOINTS = 26          
SAFETY_MAX_STEPS = 1500       
EVAL_WINDOW = 50             
MIN_EVAL_EPISODE = 200      

ALPHA_START = 0.15
ALPHA_END = 0.02
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.01
EPS_DECAY = 0.9988

FIXED_DELTA_TIME = 0.02
DECISION_PERIOD = 5
STEP_DURATION_S = FIXED_DELTA_TIME * DECISION_PERIOD


def extract_state_r7(obs_list):
    ray_distances, kinematics = None, None
    for obs in obs_list:
        flat = obs.flatten()
        if flat.shape[0] == 15:
            ray_distances = flat[2::3]
        elif flat.shape[0] == 2:
            kinematics = flat
    return np.concatenate([ray_distances, kinematics]).astype(np.float32)


def discretize_state(state):
    ray_bins = np.digitize(state[:5], bins=[0.25, 0.60])
    speed_bin = int(np.digitize(state[5], bins=[0.45]))
    angle_bin = int(np.digitize(state[6], bins=[-0.35, -0.10, 0.10, 0.35]))
    return (*ray_bins, speed_bin, angle_bin)


def train():
    np.random.seed(42)

    engine_channel = EngineConfigurationChannel()
    env = UnityEnvironment(file_name=ENV_PATH, seed=42, side_channels=[engine_channel], no_graphics=True)
    engine_channel.set_configuration_parameters(time_scale=20.0)

    env.reset()
    behavior_name = list(env.behavior_specs.keys())[0]

    q_table = np.zeros((3, 3, 3, 3, 3, 2, 5, 5), dtype=np.float32)
    epsilon = EPS_START

    recent_scores = deque(maxlen=EVAL_WINDOW)
    best_score = (-1.0, -float("inf"), -float("inf"))
    best_episode = -1

    with open("qlearning_metrics.csv", mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "episode", "reward", "steps", "sim_time_s",
            "checkpoints", "laps_distance", "lap1_time_s", "lap2_time_s", "epsilon"
        ])

        try:
            for episode in range(1, NUM_EPISODES + 1):
                env.reset()
                decision_steps, terminal_steps = env.get_steps(behavior_name)
                state = extract_state_r7(decision_steps.obs)
                s_idx = discretize_state(state)

                alpha = max(ALPHA_END, ALPHA_START * (1.0 - episode / NUM_EPISODES))
                episode_reward = 0.0
                steps = 0
                checkpoints = 0
                lap_timestamps = []
                done = False
                truncated = False

                while not done and not truncated and steps < SAFETY_MAX_STEPS:
                    if np.random.rand() < epsilon:
                        action = np.random.randint(0, 5)
                    else:
                        action = int(np.argmax(q_table[s_idx]))

                    env.set_actions(behavior_name, ActionTuple(discrete=np.array([[action]], dtype=np.int32)))
                    env.step()
                    steps += 1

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

                    next_s_idx = discretize_state(next_state)

                    best_next_q = 0.0 if crashed else float(np.max(q_table[next_s_idx]))
                    td_target = reward + GAMMA * best_next_q
                    q_table[s_idx][action] += alpha * (td_target - q_table[s_idx][action])

                    s_idx = next_s_idx
                    episode_reward += reward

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
                        np.save("best_q_table.npy", q_table)

                writer.writerow([
                    episode, round(episode_reward, 3), steps, sim_time_s,
                    checkpoints, laps_distance, lap1_time_s, lap2_time_s, round(epsilon, 4)
                ])

                if episode % 50 == 0:
                    f.flush()

                if episode % 10 == 0:
                    print(
                        f"[Q-Learning] Ep {episode}/{NUM_EPISODES} | Recomp: {episode_reward:.2f} | "
                        f"Ckpts: {checkpoints}/{MAX_CHECKPOINTS} ({laps_distance:.2f}v) | "
                        f"Pasos: {steps} ({sim_time_s:.1f}s) | Eps: {epsilon:.3f} | Mejor Ep: {best_episode}"
                    )

        finally:
            f.flush()
            if best_episode == -1:
                np.save("best_q_table.npy", q_table)
            np.save("q_table.npy", q_table)
            env.close()
            print(
                f"Entrenamiento finalizado. Mejor modelo Ep {best_episode} "
                f"(Ckpts: {best_score[0]:.1f} | Recomp: {best_score[1]:.2f} | Pasos: {-best_score[2]:.1f})"
            )


if __name__ == "__main__":
    train()