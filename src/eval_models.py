import csv
import os
import time
import numpy as np
import torch
import torch.nn as nn
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel

# ==============================================================================
# CONFIGURACIÓN DE EVALUACIÓN
# ==============================================================================
# Pista entrenamiento: ENV_PATH = "./Build_Car/ProyectoCarroIA.exe", TRACK_TAG = "pista_original"
# Pista inédita T/J:   ENV_PATH = "./Build_Car_Pista8/ProyectoCarroIA.exe", TRACK_TAG = "pista_8"
# Pista T/J espejo:    ENV_PATH = "./Build_Car_Pista8_Mirror/ProyectoCarroIA.exe", TRACK_TAG = "pista_8_mirror"
ENV_PATH = "./Build_Car_Pista8_Mirror/ProyectoCarroIA.exe"
TRACK_TAG = "pista_8_mirror"

# Archivo de condiciones iniciales aleatorias con semilla fija
INIT_CONDITIONS_CSV = "init_conditions_100.csv"
USE_RANDOM_INIT = False        # True = usa init_conditions_100.csv | False = arranca en (0, 0)

TEST_EPISODES = 100
CHECKPOINTS_PER_LAP = 12
MAX_CHECKPOINTS = 26          # 2 vueltas completas (24) + 2 checkpoints
SAFETY_MAX_STEPS = 1500       # Seguro anti-bucle sincronizado con entrenamiento

# Tiempo físico de Unity
FIXED_DELTA_TIME = 0.02
DECISION_PERIOD = 5
STEP_DURATION_S = FIXED_DELTA_TIME * DECISION_PERIOD

# Hiperparámetros de decisión de SPOM_DQN (sincronizados con train_dqn_spom.py unificado)
ZETA_MARGIN = 0.08
BETA_POL = 60.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_init_conditions(csv_path, num_episodes):
    """Carga (lateral_offset_m, yaw_offset_deg) desde init_conditions_100.csv."""
    if not USE_RANDOM_INIT or not os.path.exists(csv_path):
        if USE_RANDOM_INIT:
            print(f"[AVISO] No se encontró '{csv_path}'. Se evaluará sin perturbación (0.0 m, 0.0°).")
        return [(0.0, 0.0)] * num_episodes

    conditions = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            conditions.append((float(row["lateral_offset_m"]), float(row["yaw_offset_deg"])))

    if len(conditions) < num_episodes:
        raise ValueError(f"'{csv_path}' solo tiene {len(conditions)} filas y se pidieron {num_episodes}.")
    return conditions[:num_episodes]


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


class DQN(nn.Module):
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


def run_evaluation(env, behavior_name, agent_name, policy_fn, env_params_channel, init_conditions, csv_writer=None):
    rewards, steps_list, sim_times, checkpoints_list = [], [], [], []
    success_list, crash_list = [], []
    lap1_times, lap2_times = [], []

    t_start = time.time()

    for ep in range(1, TEST_EPISODES + 1):
        lat_offset, yaw_offset = init_conditions[ep - 1]
        env_params_channel.set_float_parameter("init_lateral_offset", lat_offset)
        env_params_channel.set_float_parameter("init_yaw_deg", yaw_offset)

        env.reset()
        decision_steps, terminal_steps = env.get_steps(behavior_name)
        state = extract_state_r7(decision_steps.obs)

        ep_reward = 0.0
        steps = 0
        checkpoints = 0
        lap_timestamps = []
        done = False
        truncated = False
        crashed = False

        while not done and not truncated and steps < SAFETY_MAX_STEPS:
            action = policy_fn(state)
            env.set_actions(behavior_name, ActionTuple(discrete=np.array([[action]], dtype=np.int32)))
            env.step()
            steps += 1

            decision_steps, terminal_steps = env.get_steps(behavior_name)
            if len(terminal_steps) > 0:
                term_rew = float(terminal_steps.reward[0])
                ep_reward += term_rew
                crashed = (term_rew <= -4.5)
                done = True
            else:
                step_rew = float(decision_steps.reward[0])
                ep_reward += step_rew
                state = extract_state_r7(decision_steps.obs)

                if step_rew >= 18.0:
                    checkpoints += 1
                    lap_timestamps.append(round(steps * STEP_DURATION_S, 2))
                elif step_rew >= 4.0:
                    checkpoints += 1
                    if checkpoints % CHECKPOINTS_PER_LAP == 0:
                        lap_timestamps.append(round(steps * STEP_DURATION_S, 2))

                if checkpoints >= MAX_CHECKPOINTS:
                    truncated = True

        sim_time_s = round(steps * STEP_DURATION_S, 2)
        laps_distance = round(checkpoints / CHECKPOINTS_PER_LAP, 2)
        t_v1 = lap_timestamps[0] if len(lap_timestamps) >= 1 else None
        t_v2 = round(lap_timestamps[1] - lap_timestamps[0], 2) if len(lap_timestamps) >= 2 else None

        if truncated:
            status = "COMPLETADO"
        elif crashed:
            status = "CHOQUE"
        elif done:
            status = "TERMINAL"
        else:
            status = "TIEMPO_MAX"

        rewards.append(ep_reward)
        steps_list.append(steps)
        sim_times.append(sim_time_s)
        checkpoints_list.append(checkpoints)
        success_list.append(1.0 if truncated else 0.0)
        crash_list.append(1.0 if crashed else 0.0)

        if t_v1 is not None:
            lap1_times.append(t_v1)
        if t_v2 is not None:
            lap2_times.append(t_v2)

        if csv_writer is not None:
            csv_writer.writerow([
                TRACK_TAG, agent_name, ep, round(lat_offset, 4), round(yaw_offset, 4),
                status, round(ep_reward, 3), steps, sim_time_s,
                checkpoints, laps_distance,
                t_v1 if t_v1 is not None else -1.0,
                t_v2 if t_v2 is not None else -1.0
            ])

        if ep % 20 == 0 or ep == TEST_EPISODES:
            elapsed = time.time() - t_start
            print(
                f"[{agent_name}] Progreso: {ep:3d}/{TEST_EPISODES} ep ({elapsed:5.1f}s) | "
                f"Éxito parcial: {np.mean(success_list)*100:5.1f}% | "
                f"Recomp. media: {np.mean(rewards):6.2f}"
            )

    stats = {
        "track": TRACK_TAG,
        "model": agent_name,
        "episodes": TEST_EPISODES,
        "success_rate": float(np.mean(success_list) * 100.0),
        "crash_rate": float(np.mean(crash_list) * 100.0),
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards, ddof=1)),
        "median_reward": float(np.median(rewards)),
        "mean_ckpts": float(np.mean(checkpoints_list)),
        "std_ckpts": float(np.std(checkpoints_list, ddof=1)),
        "median_ckpts": float(np.median(checkpoints_list)),
        "mean_steps": float(np.mean(steps_list)),
        "mean_time": float(np.mean(sim_times)),
        "n_v1": len(lap1_times),
        "mean_v1": float(np.mean(lap1_times)) if lap1_times else -1.0,
        "std_v1": float(np.std(lap1_times, ddof=1)) if len(lap1_times) > 1 else 0.0,
        "n_v2": len(lap2_times),
        "mean_v2": float(np.mean(lap2_times)) if lap2_times else -1.0,
        "std_v2": float(np.std(lap2_times, ddof=1)) if len(lap2_times) > 1 else 0.0,
    }

    v1_str = f"{stats['mean_v1']:.2f} ± {stats['std_v1']:.2f}s (n={stats['n_v1']})" if stats["n_v1"] > 0 else "N/A"
    v2_str = f"{stats['mean_v2']:.2f} ± {stats['std_v2']:.2f}s (n={stats['n_v2']})" if stats["n_v2"] > 0 else "N/A"

    print(f"\n--- Resumen Estadístico: {agent_name} [{TRACK_TAG}] ({TEST_EPISODES} episodios, eps=0) ---")
    print(f"Tasa de éxito (26 ckpts) : {stats['success_rate']:.1f}%")
    print(f"Tasa de choques/atascos  : {stats['crash_rate']:.1f}%")
    print(f"Recompensa (Media ± DE)  : {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f} (Mediana: {stats['median_reward']:.2f})")
    print(f"Checkpoints (Media ± DE) : {stats['mean_ckpts']:.2f} ± {stats['std_ckpts']:.2f} / {MAX_CHECKPOINTS} (Mediana: {stats['median_ckpts']:.1f})")
    print(f"Tiempo Vuelta 1          : {v1_str}")
    print(f"Tiempo Vuelta 2          : {v2_str}\n")

    return stats


def main():
    init_conditions = load_init_conditions(INIT_CONDITIONS_CSV, TEST_EPISODES)

    engine_channel = EngineConfigurationChannel()
    env_params_channel = EnvironmentParametersChannel()
    env = UnityEnvironment(
        file_name=ENV_PATH,
        seed=100,
        side_channels=[engine_channel, env_params_channel],
        no_graphics=True
    )
    engine_channel.set_configuration_parameters(time_scale=20.0)

    env.reset()
    behavior_name = list(env.behavior_specs.keys())[0]
    all_stats = []

    suffix = "_randinit" if USE_RANDOM_INIT else ""
    results_csv = f"eval_results_100ep_{TRACK_TAG}{suffix}.csv"
    summary_csv = f"eval_summary_100ep_{TRACK_TAG}{suffix}.csv"

    with open(results_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "track", "model", "episode", "init_lateral_offset_m", "init_yaw_deg",
            "status", "reward", "steps", "sim_time_s", "checkpoints",
            "laps_distance", "lap1_time_s", "lap2_time_s"
        ])

        try:
            # 1. Q-Learning Tabular
            q_path = "best_q_table.npy" if os.path.exists("best_q_table.npy") else "q_table.npy"
            if os.path.exists(q_path):
                print(f"Cargando Q-Learning desde: {q_path}")
                q_table = np.load(q_path)
                q_policy = lambda s: int(np.argmax(q_table[discretize_state(s)]))
                all_stats.append(run_evaluation(
                    env, behavior_name, "Q-Learning Tabular", q_policy,
                    env_params_channel, init_conditions, writer
                ))

            # 2. DQN Base
            dqn_path = "best_dqn_model.pth" if os.path.exists("best_dqn_model.pth") else "dqn_model.pth"
            if os.path.exists(dqn_path):
                print(f"Cargando DQN Base desde: {dqn_path}")
                dqn_model = DQN(7, 5).to(device)
                dqn_model.load_state_dict(torch.load(dqn_path, map_location=device, weights_only=True))
                dqn_model.eval()

                def dqn_policy(s):
                    with torch.no_grad():
                        t = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                        return int(dqn_model(t).argmax(dim=1).item())

                all_stats.append(run_evaluation(
                    env, behavior_name, "DQN Base", dqn_policy,
                    env_params_channel, init_conditions, writer
                ))

            # 3. Double DQN (DDQN)
            ddqn_path = "best_ddqn_model.pth" if os.path.exists("best_ddqn_model.pth") else "ddqn_model.pth"
            if os.path.exists(ddqn_path):
                print(f"Cargando Double DQN (DDQN) desde: {ddqn_path}")
                ddqn_model = DQN(7, 5).to(device)
                ddqn_model.load_state_dict(torch.load(ddqn_path, map_location=device, weights_only=True))
                ddqn_model.eval()

                def ddqn_policy(s):
                    with torch.no_grad():
                        t = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                        return int(ddqn_model(t).argmax(dim=1).item())

                all_stats.append(run_evaluation(
                    env, behavior_name, "Double DQN (DDQN)", ddqn_policy,
                    env_params_channel, init_conditions, writer
                ))

            # 4. DQN-SPOM (Doble cabeza Q_r y Q_h con filtro de riesgo SA-REF)
            spom_path = "best_dqn_spom_model.pth" if os.path.exists("best_dqn_spom_model.pth") else "dqn_spom_model.pth"
            if os.path.exists(spom_path):
                print(f"Cargando DQN-SPOM desde: {spom_path}")
                spom_model = SPOM_DQN(7, 5).to(device)
                spom_model.load_state_dict(torch.load(spom_path, map_location=device, weights_only=True))
                spom_model.eval()

                def spom_policy(s):
                    with torch.no_grad():
                        t = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                        q_r, q_h = spom_model(t)
                        zeta_s = q_h.min(dim=1, keepdim=True)[0] + ZETA_MARGIN
                        excess_risk = torch.clamp(q_h - zeta_s, min=0.0)
                        q_pol = q_r - BETA_POL * excess_risk
                        return int(q_pol.argmax(dim=1).item())

                def spom_no_pol_policy(s):
                    with torch.no_grad():
                        t = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                        q_r, _ = spom_model(t)
                        return int(q_r.argmax(dim=1).item())

                all_stats.append(run_evaluation(
                    env, behavior_name, "DQN-SPOM (sin pol.)", spom_no_pol_policy,
                    env_params_channel, init_conditions, writer
                ))

                all_stats.append(run_evaluation(
                    env, behavior_name, "DQN-SPOM (con pol.)", spom_policy,
                    env_params_channel, init_conditions, writer
                ))

            if all_stats:
                with open(summary_csv, mode="w", newline="", encoding="utf-8") as sf:
                    s_writer = csv.writer(sf)
                    s_writer.writerow([
                        "track", "model", "episodes", "success_rate_pct", "crash_rate_pct",
                        "mean_reward", "std_reward", "median_reward",
                        "mean_ckpts", "std_ckpts", "median_ckpts",
                        "mean_v1_s", "std_v1_s", "n_v1",
                        "mean_v2_s", "std_v2_s", "n_v2"
                    ])
                    for st in all_stats:
                        s_writer.writerow([
                            st["track"], st["model"], st["episodes"],
                            round(st["success_rate"], 2), round(st["crash_rate"], 2),
                            round(st["mean_reward"], 2), round(st["std_reward"], 2), round(st["median_reward"], 2),
                            round(st["mean_ckpts"], 2), round(st["std_ckpts"], 2), round(st["median_ckpts"], 2),
                            round(st["mean_v1"], 2), round(st["std_v1"], 2), st["n_v1"],
                            round(st["mean_v2"], 2), round(st["std_v2"], 2), st["n_v2"]
                        ])

                print("=" * 136)
                print(
                    f"{'Algoritmo':20s} | {'Éxito':7s} | {'Choques':7s} | {'Recomp. (Media ± DE)':21s} | "
                    f"{'Mediana':8s} | {'Ckpts (Media ± DE)':19s} | {'Vuelta 1 (s)':16s} | {'Vuelta 2 (s)':16s}"
                )
                print("-" * 136)
                for st in all_stats:
                    v1_fmt = f"{st['mean_v1']:.2f} ± {st['std_v1']:.2f}" if st["n_v1"] > 0 else "N/A"
                    v2_fmt = f"{st['mean_v2']:.2f} ± {st['std_v2']:.2f}" if st["n_v2"] > 0 else "N/A"
                    print(
                        f"{st['model']:20s} | {st['success_rate']:6.1f}% | {st['crash_rate']:6.1f}% | "
                        f"{st['mean_reward']:8.2f} ± {st['std_reward']:7.2f} | {st['median_reward']:8.2f} | "
                        f"{st['mean_ckpts']:6.2f} ± {st['std_ckpts']:5.2f}/26 | "
                        f"{v1_fmt:16s} | {v2_fmt:16s}"
                    )
                print("=" * 136)
                print(f"Archivos exportados: '{results_csv}' y '{summary_csv}'")

        finally:
            f.flush()
            env.close()


if __name__ == "__main__":
    main()