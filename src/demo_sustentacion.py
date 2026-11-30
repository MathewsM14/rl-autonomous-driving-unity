import os
import numpy as np
import torch
import torch.nn as nn
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

# ==============================================================================
# 1. RUTAS DE EJECUTABLES Y MODELOS
# ==============================================================================
PISTAS = {
    "1": ("Pista de Entrenamiento (Ovalada)", "./Build_Car/ProyectoCarroIA.exe"),
    "2": ("Pista Inédita T/J (Zero-Shot)",     "./Build_Car_Pista8/ProyectoCarroIA.exe"),
}

Q_TABLE_PATH = "models/best_q_table.npy"
DQN_PATH     = "models/best_dqn_model.pth"
SPOM_PATH    = "models/best_dqn_spom_model.pth"

# Parámetros físicos y de control
CHECKPOINTS_PER_LAP = 12
MAX_CHECKPOINTS     = 26
SAFETY_MAX_STEPS    = 1500
FIXED_DELTA_TIME    = 0.02
DECISION_PERIOD     = 5
STEP_DURATION_S     = FIXED_DELTA_TIME * DECISION_PERIOD

# Hiperparámetros SPOM_DQN
ZETA_MARGIN = 0.08
BETA_POL    = 60.0

ACCIONES_STR = ["Fuerte Izq", "Suave Izq ", "Recto     ", "Suave Der ", "Fuerte Der"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 2. EXTRACCIÓN DE ESTADO Y ARQUITECTURAS
# ==============================================================================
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
    """Arquitectura exacta con self.backbone, self.q_reward_head y self.q_safety_head."""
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


# ==============================================================================
# 3. CARGA DE LOS 3 MODELOS ENTRENADOS
# ==============================================================================
def cargar_politicas():
    politicas = {}

    # 1. Q-Learning Tabular
    if os.path.exists(Q_TABLE_PATH):
        q_table = np.load(Q_TABLE_PATH)
        def q_policy(state):
            action = int(np.argmax(q_table[discretize_state(state)]))
            return action, f"Acción: {ACCIONES_STR[action]}"
        politicas["1"] = (f"Q-Learning Tabular ({Q_TABLE_PATH})", q_policy)
    else:
        print(f"[AVISO] No se encontró {Q_TABLE_PATH}")

    # 2. DQN Base
    if os.path.exists(DQN_PATH):
        dqn_model = DQN(7, 5).to(device)
        dqn_model.load_state_dict(torch.load(DQN_PATH, map_location=device, weights_only=True))
        dqn_model.eval()
        def dqn_policy(state):
            with torch.no_grad():
                t = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                q_vals = dqn_model(t)
                action = int(q_vals.argmax(dim=1).item())
                return action, f"Acción: {ACCIONES_STR[action]} | Max Q: {q_vals.max().item():6.2f}"
        politicas["2"] = (f"DQN Base ({DQN_PATH})", dqn_policy)
    else:
        print(f"[AVISO] No se encontró {DQN_PATH}")

    # 3. DQN-SPOM
    if os.path.exists(SPOM_PATH):
        spom_model = SPOM_DQN(7, 5).to(device)
        spom_model.load_state_dict(torch.load(SPOM_PATH, map_location=device, weights_only=True))
        spom_model.eval()
        def spom_policy(state):
            with torch.no_grad():
                t = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                q_r, q_h = spom_model(t)
                zeta_s = q_h.min(dim=1, keepdim=True)[0] + ZETA_MARGIN
                excess_risk = torch.clamp(q_h - zeta_s, min=0.0)
                q_pol = q_r - BETA_POL * excess_risk
                action = int(q_pol.argmax(dim=1).item())
                riesgo = float(q_h[0, action].item())
                alerta = " [FILTRO ACTIVO]" if float(excess_risk.max().item()) > 0 else ""
                return action, f"Acción: {ACCIONES_STR[action]} | Riesgo Qh: {riesgo:.3f}{alerta}"
        politicas["3"] = (f"DQN-SPOM Seguro ({SPOM_PATH})", spom_policy)
    else:
        print(f"[AVISO] No se encontró {SPOM_PATH}")

    return politicas


# ==============================================================================
# 4. DEMOSTRACIÓN VISUAL EN TIEMPO REAL
# ==============================================================================
def ejecutar_demo_visual(env, behavior_name, nombre_agente, policy_fn):
    print(f"\n>>> Ejecutando demostración en vivo: {nombre_agente}")
    print(">>> Presiona Ctrl + C en la consola para detener este recorrido y volver al menú.\n")

    env.reset()
    decision_steps, terminal_steps = env.get_steps(behavior_name)
    state = extract_state_r7(decision_steps.obs)

    steps = 0
    checkpoints = 0
    lap_timestamps = []
    done = False
    truncated = False
    crashed = False

    try:
        while not done and not truncated and steps < SAFETY_MAX_STEPS:
            action, info_str = policy_fn(state)
            env.set_actions(behavior_name, ActionTuple(discrete=np.array([[action]], dtype=np.int32)))
            env.step()
            steps += 1

            decision_steps, terminal_steps = env.get_steps(behavior_name)
            if len(terminal_steps) > 0:
                term_rew = float(terminal_steps.reward[0])
                crashed = (term_rew <= -4.5)
                done = True
            else:
                step_rew = float(decision_steps.reward[0])
                state = extract_state_r7(decision_steps.obs)

                # Detección de checkpoints (+5.0) y vuelta completa (+20.0)
                if step_rew >= 18.0:
                    checkpoints += 1
                    t_s = round(steps * STEP_DURATION_S, 2)
                    lap_timestamps.append(t_s)
                    vuelta_num = len(lap_timestamps)
                    t_vuelta = t_s if vuelta_num == 1 else round(lap_timestamps[1] - lap_timestamps[0], 2)
                    print(f"  ★ VUELTA {vuelta_num} COMPLETADA en {t_vuelta:.2f} s | Ckpt {checkpoints:02d}/26 | {info_str}")

                elif step_rew >= 4.0:
                    checkpoints += 1
                    t_s = round(steps * STEP_DURATION_S, 2)
                    if checkpoints % CHECKPOINTS_PER_LAP == 0:
                        lap_timestamps.append(t_s)
                    print(f"  [Ckpt {checkpoints:02d}/26 | t={t_s:5.1f}s] Vel: {state[5]:.2f} | {info_str}")

                if checkpoints >= MAX_CHECKPOINTS:
                    truncated = True

        sim_time_s = round(steps * STEP_DURATION_S, 2)
        if truncated:
            print(f"\n[ÉXITO] {nombre_agente} completó los 26 checkpoints en {sim_time_s:.2f} s sin colisiones.")
        elif crashed:
            print(f"\n[CHOQUE] {nombre_agente} colisionó en el checkpoint {checkpoints}/26 (t = {sim_time_s:.2f} s).")
        else:
            print(f"\n[LÍMITE DE TIEMPO] Alcanzó {SAFETY_MAX_STEPS} pasos ({checkpoints}/26 checkpoints).")

    except KeyboardInterrupt:
        print(f"\n[PAUSADO] Demostración detenida manualmente en el paso {steps} ({checkpoints}/26 checkpoints).")


# ==============================================================================
# 5. INICIALIZACIÓN DE UNITY EN MODO VENTANA Y MENÚ PRINCIPAL
# ==============================================================================
def abrir_entorno_unity(exe_path):
    print(f"\nAbriendo Unity en modo ventana: {exe_path} ...")
    engine_channel = EngineConfigurationChannel()
    env = UnityEnvironment(
        file_name=exe_path,
        seed=100,
        side_channels=[engine_channel],
        no_graphics=False,
        additional_args=[
            "-screen-fullscreen", "0",
            "-screen-width", "1024",
            "-screen-height", "640"
        ]
    )
    engine_channel.set_configuration_parameters(
        width=1024,
        height=640,
        time_scale=1.0,
        target_frame_rate=60
    )
    env.reset()
    behavior_name = list(env.behavior_specs.keys())[0]
    return env, behavior_name


def main():
    politicas = cargar_politicas()
    if not politicas:
        print("Error: No se encontraron archivos de modelos (.npy o .pth) en esta carpeta.")
        return

    pista_actual = "1"
    nombre_pista, ruta_exe = PISTAS[pista_actual]
    env, behavior_name = abrir_entorno_unity(ruta_exe)

    try:
        while True:
            print("\n" + "=" * 68)
            print(f"  DEMOSTRACIÓN EN VIVO | ESCENARIO ACTUAL: {nombre_pista}")
            print("=" * 68)
            for k, (nombre_mod, _) in politicas.items():
                print(f"  [{k}] Demostrar {nombre_mod}")
            print("  [C] Cambiar de pista (Entrenamiento <-> Inédita T/J)")
            print("  [0] Salir")
            print("-" * 68)

            opcion = input("Elige una opción: ").strip().upper()

            if opcion == "0":
                break
            elif opcion == "C":
                env.close()
                pista_actual = "2" if pista_actual == "1" else "1"
                nombre_pista, ruta_exe = PISTAS[pista_actual]
                env, behavior_name = abrir_entorno_unity(ruta_exe)
            elif opcion in politicas:
                nombre_mod, policy_fn = politicas[opcion]
                ejecutar_demo_visual(env, behavior_name, nombre_mod, policy_fn)
            else:
                print("Opción no válida.")
    finally:
        env.close()
        print("Unity cerrado correctamente.")


if __name__ == "__main__":
    main()