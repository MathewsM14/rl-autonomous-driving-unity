import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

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

COLORS = {
    "Q-Learning Tabular": "#0072B2",  # Azul
    "DQN Base": "#D55E00",            # Naranja
    "Double DQN (DDQN)": "#CC79A7",   # Magenta/Púrpura
    "DQN-SPOM (Seguro)": "#009E73",   # Verde esmeralda
}

LABELS_SHORT = ["Q-Learning\nTabular", "DQN\nBase", "Double DQN\n(DDQN)", "DQN-SPOM\n(Propuesto)"]
ALGOS = ["Q-Learning Tabular", "DQN Base", "Double DQN (DDQN)", "DQN-SPOM (Seguro)"]

# Respaldo inicial (los valores de DDQN se sobreescriben automáticamente desde los CSV al correr eval_models.py)
fallback_data = {
    "train": {
        "success": [92.0, 54.0, np.nan, 99.0],
        "crash":   [8.0, 46.0, np.nan, 1.0],
        "rew_m":   [275.59, 215.84, np.nan, 290.05],
        "rew_sd":  [35.08, 90.93, np.nan, 22.50],
        "ckpt_m":  [25.28, 20.38, np.nan, 25.82],
        "ckpt_sd": [2.67, 7.26, np.nan, 1.80],
        "lap1_m":  [25.31, 20.45, np.nan, 22.67],
        "lap1_sd": [0.51, 0.19, np.nan, 0.29],
        "lap2_m":  [21.10, 17.51, np.nan, 21.36],
        "lap2_sd": [0.51, 0.24, np.nan, 0.32],
    },
    "tj": {
        "success": [8.0, 0.0, np.nan, 100.0],
        "crash":   [90.0, 100.0, np.nan, 0.0],
        "rew_m":   [156.58, 11.71, np.nan, 374.06],
        "rew_sd":  [121.55, 5.58, np.nan, 0.30],
        "ckpt_m":  [12.16, 2.06, np.nan, 26.00],
        "ckpt_sd": [8.27, 0.42, np.nan, 0.00],
        "lap1_m":  [45.51, np.nan, np.nan, 38.73],
        "lap1_sd": [3.11, np.nan, np.nan, 0.32],
        "lap2_m":  [40.38, np.nan, np.nan, 37.61],
        "lap2_sd": [1.59, np.nan, np.nan, 0.28],
    }
}


def parse_float(val):
    if val is None or str(val).strip() in ("", "N/A", "nan", "NaN", "-1", "-1.0"):
        return np.nan
    return float(str(val).replace("%", "").strip())


def match_algo_index(algo_name):
    low = algo_name.lower()
    if "q-learning" in low or "qlearning" in low:
        return 0
    if "double" in low or "ddqn" in low:
        return 2
    if "spom" in low:
        return 3
    if "dqn" in low:
        return 1
    return -1


def load_summary_csv(filepath, default_dict):
    if not os.path.exists(filepath):
        print(f"[Aviso] No se encontró '{filepath}', usando valores de respaldo.")
        return default_dict
    parsed = {k: list(v) for k, v in default_dict.items()}
    with open(filepath, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            algo_name = row.get("model") or row.get("algorithm") or row.get("Algoritmo") or ""
            idx = match_algo_index(algo_name)
            if idx != -1:
                parsed["success"][idx] = parse_float(row.get("success_rate_pct") or row.get("success_rate"))
                parsed["crash"][idx] = parse_float(row.get("crash_rate_pct") or row.get("crash_rate"))
                parsed["rew_m"][idx] = parse_float(row.get("mean_reward") or row.get("reward_mean"))
                parsed["rew_sd"][idx] = parse_float(row.get("std_reward") or row.get("reward_std"))
                parsed["ckpt_m"][idx] = parse_float(row.get("mean_ckpts") or row.get("checkpoints_mean"))
                parsed["ckpt_sd"][idx] = parse_float(row.get("std_ckpts") or row.get("checkpoints_std"))
                parsed["lap1_m"][idx] = parse_float(row.get("mean_v1_s") or row.get("lap1_mean"))
                parsed["lap1_sd"][idx] = parse_float(row.get("std_v1_s") or row.get("lap1_std"))
                parsed["lap2_m"][idx] = parse_float(row.get("mean_v2_s") or row.get("lap2_mean"))
                parsed["lap2_sd"][idx] = parse_float(row.get("std_v2_s") or row.get("lap2_std"))
    return parsed


data = {
    "train": load_summary_csv("eval_summary_100ep_pista_original.csv", fallback_data["train"]),
    "tj": load_summary_csv("eval_summary_100ep_pista_8.csv", fallback_data["tj"]),
}

fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.0))
plt.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.08, wspace=0.26, hspace=0.42)

legend_tracks = [
    Patch(facecolor="#777777", alpha=0.55, edgecolor="black", label="Pista de Entrenamiento (Barras lisas)"),
    Patch(facecolor="#777777", alpha=1.0, edgecolor="black", hatch="//", label="Pista Inédita T/J - Sin reentrenamiento (Barras rayadas)"),
]
fig.legend(
    handles=legend_tracks, loc="upper center", bbox_to_anchor=(0.5, 0.98),
    ncol=2, frameon=True, facecolor="#F8F9FA", edgecolor="#CCCCCC", fontsize=8.4
)

x = np.arange(len(ALGOS))
width = 0.35

# PANEL (a): Tasa de Éxito (%)
ax = axes[0, 0]
rects1 = ax.bar(
    x - width/2, data["train"]["success"], width,
    color=[COLORS[a] for a in ALGOS], alpha=0.55, edgecolor="black", linewidth=0.8
)
rects2 = ax.bar(
    x + width/2, data["tj"]["success"], width,
    color=[COLORS[a] for a in ALGOS], alpha=1.0, edgecolor="black", linewidth=0.9,
    hatch="//"
)

ax.set_title("(a) Tasa de Éxito (N = 100 episodios)", pad=8)
ax.set_ylabel("Episodios Completados (%)")
ax.set_xticks(x)
ax.set_xticklabels(LABELS_SHORT)
ax.set_ylim(0, 118)

for r in rects1:
    h = r.get_height()
    if not np.isnan(h):
        ax.annotate(f"{h:.0f}%", xy=(r.get_x() + r.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.6)
for r in rects2:
    h = r.get_height()
    if not np.isnan(h):
        ax.annotate(f"{h:.0f}%", xy=(r.get_x() + r.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.6, fontweight="bold")

# PANEL (b): Distancia Media Recorrida (Puntos de control / 26)
ax = axes[0, 1]
r_ck1 = ax.bar(
    x - width/2, data["train"]["ckpt_m"], width,
    yerr=data["train"]["ckpt_sd"], capsize=3, error_kw={"elinewidth": 0.9},
    color=[COLORS[a] for a in ALGOS], alpha=0.55, edgecolor="black", linewidth=0.8
)
r_ck2 = ax.bar(
    x + width/2, data["tj"]["ckpt_m"], width,
    yerr=data["tj"]["ckpt_sd"], capsize=3, error_kw={"elinewidth": 0.9},
    color=[COLORS[a] for a in ALGOS], alpha=1.0, edgecolor="black", linewidth=0.9,
    hatch="//"
)

ax.axhline(26, color="#333333", linestyle=":", linewidth=1.1, label="Meta (26)")
ax.axhline(12, color="#666666", linestyle="--", linewidth=0.9, label="1 Vuelta (12)")

ax.set_title("(b) Distancia Recorrida (Puntos de control ± DE)", pad=8)
ax.set_ylabel("Puntos de Control Alcanzados")
ax.set_xticks(x)
ax.set_xticklabels(LABELS_SHORT)
ax.set_ylim(0, 34.5)

for r, sd in zip(r_ck1, data["train"]["ckpt_sd"]):
    h = r.get_height()
    if not np.isnan(h):
        ax.annotate(f"{h:.1f}", xy=(r.get_x() + r.get_width()/2, h + sd),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.3)
for r, sd in zip(r_ck2, data["tj"]["ckpt_sd"]):
    h = r.get_height()
    if not np.isnan(h):
        ax.annotate(f"{h:.1f}", xy=(r.get_x() + r.get_width()/2, h + sd),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.3, fontweight="bold")

ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)

# PANEL (c): Recompensa Acumulada (Media ± DE)
ax = axes[1, 0]
r_rw1 = ax.bar(
    x - width/2, data["train"]["rew_m"], width,
    yerr=data["train"]["rew_sd"], capsize=3, error_kw={"elinewidth": 0.9},
    color=[COLORS[a] for a in ALGOS], alpha=0.55, edgecolor="black", linewidth=0.8
)
r_rw2 = ax.bar(
    x + width/2, data["tj"]["rew_m"], width,
    yerr=data["tj"]["rew_sd"], capsize=3, error_kw={"elinewidth": 0.9},
    color=[COLORS[a] for a in ALGOS], alpha=1.0, edgecolor="black", linewidth=0.9,
    hatch="//"
)

ax.set_title("(c) Recompensa Acumulada (Media ± DE)", pad=8)
ax.set_ylabel("Recompensa Total")
ax.set_xticks(x)
ax.set_xticklabels(LABELS_SHORT)
ax.set_ylim(0, 445)

for r, sd in zip(r_rw1, data["train"]["rew_sd"]):
    h = r.get_height()
    if not np.isnan(h):
        ax.annotate(f"{h:.1f}", xy=(r.get_x() + r.get_width()/2, h + sd),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.3)
for r, sd in zip(r_rw2, data["tj"]["rew_sd"]):
    h = r.get_height()
    if not np.isnan(h):
        ax.annotate(f"{h:.1f}", xy=(r.get_x() + r.get_width()/2, h + sd),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.3, fontweight="bold")

# PANEL (d): Compromiso Seguridad–Velocidad (Tiempos de Vuelta 1 y 2)
ax = axes[1, 1]

x_groups = np.arange(4)
group_labels = [
    "Entren.\nVuelta 1",
    "Entren.\nVuelta 2",
    "Inédita (T/J)\nVuelta 1",
    "Inédita (T/J)\nVuelta 2"
]

bar_w = 0.20
for idx, algo in enumerate(ALGOS):
    vals = [
        data["train"]["lap1_m"][idx],
        data["train"]["lap2_m"][idx],
        data["tj"]["lap1_m"][idx],
        data["tj"]["lap2_m"][idx],
    ]
    errs = [
        data["train"]["lap1_sd"][idx],
        data["train"]["lap2_sd"][idx],
        data["tj"]["lap1_sd"][idx],
        data["tj"]["lap2_sd"][idx],
    ]
    offset = (idx - 1.5) * bar_w
    bars = ax.bar(
        x_groups + offset, vals, bar_w, yerr=errs, capsize=2.0,
        label=algo, color=COLORS[algo], edgecolor="black", linewidth=0.75
    )
    for b, v, sd in zip(bars, vals, errs):
        if not np.isnan(v):
            ax.annotate(f"{v:.1f}s", xy=(b.get_x() + b.get_width()/2, v + sd),
                        xytext=(0, 2.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.1, rotation=90)

ax.set_title("(d) Tiempo por Vuelta Completada", pad=8)
ax.set_ylabel("Tiempo de Simulación (s)")
ax.set_xticks(x_groups)
ax.set_xticklabels(group_labels)
ax.set_ylim(0, 62)
ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9)

plt.savefig("figura_comparativa_ieee_sin_titulo.png", bbox_inches="tight", dpi=300)
plt.savefig("figura_comparativa_ieee_sin_titulo.pdf", bbox_inches="tight")
print("Figuras generadas: 'figura_comparativa_ieee_sin_titulo.png' y 'figura_comparativa_ieee_sin_titulo.pdf'.")
plt.show()