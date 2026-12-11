import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "savefig.dpi": 600,
})

MODELS = [
    {
        "name": "Q-Learning Tabular",
        "legend_label": "Q-Learning Tabular",
        "file": "qlearning_metrics.csv",
        "color": "#0072B2",  # Azul (Okabe-Ito)
    },
    {
        "name": "DQN Base",
        "legend_label": "DQN Base",
        "file": "dqn_metrics.csv",
        "color": "#D55E00",  # Naranja (Okabe-Ito)
    },
    {
        "name": "Double DQN (DDQN)",
        "legend_label": "Double DQN (DDQN)",
        "file": "ddqn_metrics.csv",
        "color": "#CC79A7",  # Magenta/Púrpura (Okabe-Ito)
    },
    {
        "name": "DQN-SPOM (Seguro)",
        "legend_label": "DQN-SPOM (Propuesto)",
        "file": "dqn_spom_metrics.csv",
        "color": "#009E73",  # Verde esmeralda (Okabe-Ito)
    },
]

WINDOW = 50
MAX_CHECKPOINTS = 26
EPS_CONVERGENCE_EP = 3835


def rolling_stats(arr, window):
    n = len(arr)
    means = np.empty(n, dtype=np.float64)
    stds = np.empty(n, dtype=np.float64)
    for i in range(n):
        start = max(0, i - window + 1)
        window_slice = arr[start : i + 1]
        means[i] = np.mean(window_slice)
        stds[i] = np.std(window_slice, ddof=1) if len(window_slice) > 1 else 0.0
    return means, stds


def load_available_models():
    loaded = []
    for cfg in MODELS:
        if os.path.exists(cfg["file"]):
            episodes, rewards, checkpoints, lap1, lap2 = [], [], [], [], []
            with open(cfg["file"], mode="r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    episodes.append(int(row["episode"]))
                    rewards.append(float(row["reward"]))
                    checkpoints.append(float(row["checkpoints"]))
                    lap1.append(float(row["lap1_time_s"]))
                    lap2.append(float(row["lap2_time_s"]))

            if episodes:
                data = {
                    "episode": np.array(episodes, dtype=np.int32),
                    "reward": np.array(rewards, dtype=np.float64),
                    "checkpoints": np.array(checkpoints, dtype=np.float64),
                    "lap1_time_s": np.array(lap1, dtype=np.float64),
                    "lap2_time_s": np.array(lap2, dtype=np.float64),
                }
                loaded.append((cfg, data))
        else:
            print(f"[Aviso] No se encontró '{cfg['file']}', se omitirá en la gráfica.")
    return loaded


def plot_training_comparison(models_data):
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
    plt.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.08, wspace=0.25, hspace=0.40)

    ax_reward, ax_ckpts = axes[0, 0], axes[0, 1]
    ax_success, ax_laps = axes[1, 0], axes[1, 1]

    max_ep = max(int(data["episode"].max()) for _, data in models_data)

    top_handles = [
        Line2D([0], [0], color=cfg["color"], lw=2.2 if "SPOM" in cfg["name"] else 1.8, label=cfg["legend_label"])
        for cfg, _ in models_data
    ]
    if max_ep >= EPS_CONVERGENCE_EP:
        top_handles.append(
            Line2D([0], [0], color="#444444", lw=1.2, ls=":", label=f"Fin exploración (ε = 0,01, Ep. {EPS_CONVERGENCE_EP})")
        )

    fig.legend(
        handles=top_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=len(top_handles),
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
        fontsize=8.0,
    )

    for cfg, data in models_data:
        color = cfg["color"]
        ep = data["episode"]
        is_spom = "SPOM" in cfg["name"]
        lw = 2.0 if is_spom else 1.5
        zorder = 4 if is_spom else 2

        # 1. Recompensa por episodio
        rew_mean, rew_std = rolling_stats(data["reward"], WINDOW)
        ax_reward.plot(ep, rew_mean, color=color, linewidth=lw, zorder=zorder)
        ax_reward.fill_between(
            ep, rew_mean - 0.5 * rew_std, rew_mean + 0.5 * rew_std, color=color, alpha=0.10, zorder=1
        )

        # 2. Distancia recorrida (Puntos de control alcanzados)
        ckpt_mean, _ = rolling_stats(data["checkpoints"], WINDOW)
        ax_ckpts.plot(ep, ckpt_mean, color=color, linewidth=lw, zorder=zorder)

        # 3. Tasa de éxito
        completed = (data["checkpoints"] >= MAX_CHECKPOINTS).astype(np.float64) * 100.0
        success_rate, _ = rolling_stats(completed, WINDOW)
        ax_success.plot(ep, success_rate, color=color, linewidth=lw, zorder=zorder)

        # 4. Tiempo de vuelta
        mask_l1 = data["lap1_time_s"] > 0
        if np.any(mask_l1):
            l1_smooth, _ = rolling_stats(data["lap1_time_s"][mask_l1], 25)
            ax_laps.plot(
                ep[mask_l1],
                l1_smooth,
                color=color,
                linestyle="--",
                alpha=0.80,
                linewidth=lw * 0.85,
                zorder=zorder,
            )

        mask_l2 = data["lap2_time_s"] > 0
        if np.any(mask_l2):
            l2_smooth, _ = rolling_stats(data["lap2_time_s"][mask_l2], 25)
            ax_laps.plot(
                ep[mask_l2],
                l2_smooth,
                color=color,
                linestyle="-",
                linewidth=lw,
                zorder=zorder,
            )

    for ax in [ax_reward, ax_ckpts, ax_success, ax_laps]:
        if max_ep >= EPS_CONVERGENCE_EP:
            ax.axvline(EPS_CONVERGENCE_EP, color="#444444", linestyle=":", linewidth=1.2)
        ax.set_xlabel("Episodio de Entrenamiento")
        ax.set_xlim(0, max_ep + 50)

    ax_reward.set_title(f"(a) Recompensa Acumulada (Media móvil {WINDOW} ep.)", pad=8)
    ax_reward.set_ylabel("Recompensa Total")

    ax_ckpts.axhline(26, color="#222222", linestyle=":", linewidth=1.1, label="Meta Máxima (26 puntos)")
    ax_ckpts.axhline(24, color="#666666", linestyle="-.", linewidth=0.9, label="2 Vueltas (24 puntos)")
    ax_ckpts.axhline(12, color="#888888", linestyle="--", linewidth=0.9, label="1 Vuelta (12 puntos)")
    ax_ckpts.set_title(f"(b) Distancia Recorrida (Puntos de control, Media móvil {WINDOW} ep.)", pad=8)
    ax_ckpts.set_ylabel("Puntos de Control Alcanzados")
    ax_ckpts.set_ylim(0, MAX_CHECKPOINTS + 3.5)
    ax_ckpts.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.4)

    ax_success.set_title("(c) Consistencia: Tasa de Éxito Móvil (26 Puntos de control)", pad=8)
    ax_success.set_ylabel("Episodios Exitosos (%)")
    ax_success.set_ylim(-2, 108)

    ax_laps.set_title("(d) Velocidad: Tiempo por Vuelta Completada (Menor es Mejor)", pad=8)
    ax_laps.set_ylabel("Tiempo de Vuelta (s)")
    lap_legend = [
        Line2D([0], [0], color="#333333", lw=1.4, ls="--", label="Vuelta 1 (Salida desde reposo)"),
        Line2D([0], [0], color="#333333", lw=1.8, ls="-", label="Vuelta 2 (Vuelta lanzada)"),
    ]
    ax_laps.legend(handles=lap_legend, loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)

    plt.savefig("comparativa_entrenamiento_ieee_sin_titulo.png", bbox_inches="tight", dpi=300)
    plt.savefig("comparativa_entrenamiento_ieee_sin_titulo.pdf", bbox_inches="tight")
    print("\nGráficas guardadas exitosamente en 'comparativa_entrenamiento_ieee_sin_titulo.png'")
    plt.show()


def print_summary_table(models_data):
    print("\n" + "=" * 92)
    print("RESUMEN DE DESEMPEÑO (ÚLTIMOS 500 EPISODIOS DE EXPLOTACIÓN)")
    print("=" * 92)
    header = (
        f"{'Modelo':<22} | {'Recomp. Media':>13} | {'Puntos Medios':>13} | "
        f"{'Éxito 26 Puntos':>15} | {'Vuelta 1 (s)':>12} | {'Vuelta 2 (s)':>12}"
    )
    print(header)
    print("-" * 92)

    for cfg, data in models_data:
        rew_tail = data["reward"][-500:]
        ckpt_tail = data["checkpoints"][-500:]
        l1_tail = data["lap1_time_s"][-500:]
        l2_tail = data["lap2_time_s"][-500:]

        avg_rew = float(np.mean(rew_tail))
        avg_ckpt = float(np.mean(ckpt_tail))
        success_pct = float(np.mean(ckpt_tail >= MAX_CHECKPOINTS) * 100.0)

        l1_valid = l1_tail[l1_tail > 0]
        l2_valid = l2_tail[l2_tail > 0]

        l1_str = f"{np.mean(l1_valid):.2f}s" if len(l1_valid) > 0 else "N/A"
        l2_str = f"{np.mean(l2_valid):.2f}s" if len(l2_valid) > 0 else "N/A"

        print(
            f"{cfg['name']:<22} | {avg_rew:>13.2f} | {avg_ckpt:>11.2f}/26 | "
            f"{success_pct:>14.1f}% | {l1_str:>12} | {l2_str:>12}"
        )
    print("=" * 92 + "\n")


if __name__ == "__main__":
    models = load_available_models()
    if not models:
        print("No se encontraron archivos CSV de métricas en el directorio actual.")
    else:
        print_summary_table(models)
        plot_training_comparison(models)