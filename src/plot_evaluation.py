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
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "savefig.dpi": 600,
})

COLORS = {
    "Q-Learning Tabular": "#0072B2",   # Azul
    "DQN Base": "#D55E00",             # Naranja
    "Double DQN (DDQN)": "#CC79A7",    # Magenta/Púrpura
    "DQN-SPOM (Sin Pol.)": "#56B4E9",  # Azul claro
    "DQN-SPOM (Seguro)": "#009E73",    # Verde esmeralda
}

ALGOS = [
    "Q-Learning Tabular",
    "DQN Base",
    "Double DQN (DDQN)",
    "DQN-SPOM (Sin Pol.)",
    "DQN-SPOM (Seguro)",
]

LABELS_SHORT = [
    "Q-Learning\nTabular",
    "DQN\nBase",
    "Double DQN\n(DDQN)",
    "DQN-SPOM\n(Sin Pol.)",
    "DQN-SPOM\n(Seguro)",
]

# Valores verificados de respaldo (se sobreescriben automáticamente desde los CSV)
fallback_data = {
    "train": {
        "success": [85.0, 49.0, 98.0, 98.0, 97.0],
        "crash":   [15.0, 51.0, 2.0, 2.0, 3.0],
        "rew_m":   [266.35, 196.18, 288.04, 288.38, 287.53],
        "rew_sd":  [51.09, 105.41, 20.73, 30.84, 31.97],
        "ckpt_m":  [24.60, 18.68, 25.81, 25.69, 25.63],
        "ckpt_sd": [3.95, 8.64, 1.62, 2.57, 2.63],
        "lap1_m":  [25.21, 20.62, 23.16, 22.68, 22.64],
        "lap1_sd": [0.64, 0.49, 0.41, 0.28, 0.30],
        "lap2_m":  [21.10, 17.53, 21.76, 21.36, 21.36],
        "lap2_sd": [0.53, 0.24, 0.37, 0.31, 0.27],
    },
    "tj": {
        "success": [9.0, 0.0, 0.0, 100.0, 100.0],
        "crash":   [88.0, 100.0, 100.0, 0.0, 0.0],
        "rew_m":   [160.85, 9.59, 46.88, 374.09, 374.10],
        "rew_sd":  [117.62, 6.92, 25.72, 0.25, 0.28],
        "ckpt_m":  [12.48, 1.87, 4.59, 26.00, 26.00],
        "ckpt_sd": [7.96, 0.63, 1.99, 0.00, 0.00],
        "lap1_m":  [45.69, np.nan, np.nan, 38.78, 38.77],
        "lap1_sd": [3.19, np.nan, np.nan, 0.32, 0.33],
        "lap2_m":  [39.65, np.nan, np.nan, 37.60, 37.61],
        "lap2_sd": [0.79, np.nan, np.nan, 0.31, 0.26],
    },
    "mirror": {
        "success": [22.0, 0.0, 0.0, 79.0, 84.0],
        "crash":   [78.0, 100.0, 100.0, 21.0, 16.0],
        "rew_m":   [152.16, -6.47, 12.42, 293.82, 312.49],
        "rew_sd":  [134.92, 2.92, 0.20, 154.37, 139.37],
        "ckpt_m":  [11.93, 0.30, 2.00, 20.64, 21.90],
        "ckpt_sd": [8.98, 0.46, 0.00, 10.45, 9.44],
        "lap1_m":  [42.45, np.nan, np.nan, 37.18, 37.27],
        "lap1_sd": [1.66, np.nan, np.nan, 0.51, 0.57],
        "lap2_m":  [36.45, np.nan, np.nan, 36.25, 36.12],
        "lap2_sd": [0.69, np.nan, np.nan, 0.47, 0.55],
    },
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
        if "sin pol" in low or "no pol" in low or "unpol" in low:
            return 3
        return 4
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
    "train": load_summary_csv("eval_summary_100ep_pista_original_randinit.csv", fallback_data["train"]),
    "tj": load_summary_csv("eval_summary_100ep_pista_8_randinit.csv", fallback_data["tj"]),
    "mirror": load_summary_csv("eval_summary_100ep_pista_8_mirror_randinit.csv", fallback_data["mirror"]),
}

fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))
plt.subplots_adjust(left=0.06, right=0.98, top=0.89, bottom=0.09, wspace=0.22, hspace=0.42)

legend_tracks = [
    Patch(facecolor="#777777", alpha=0.45, edgecolor="black", label="Pista de Entrenamiento (lisas)"),
    Patch(facecolor="#777777", alpha=0.85, edgecolor="black", hatch="//", label="Pista Inédita T/J (//)"),
    Patch(facecolor="#777777", alpha=1.00, edgecolor="black", hatch="xx", label="Pista T/J Reflejada (xx)"),
]
fig.legend(
    handles=legend_tracks, loc="upper center", bbox_to_anchor=(0.5, 0.975),
    ncol=3, frameon=True, facecolor="#F8F9FA", edgecolor="#CCCCCC", fontsize=8.4
)

x = np.arange(len(ALGOS))
width = 0.26
offsets = [-width, 0.0, width]
track_keys = ["train", "tj", "mirror"]
alphas = [0.45, 0.85, 1.00]
hatches = ["", "//", "xx"]

# PANEL (a): Tasa de Éxito (%)
ax = axes[0, 0]
for tk, off, al, ht in zip(track_keys, offsets, alphas, hatches):
    bars = ax.bar(
        x + off, data[tk]["success"], width,
        color=[COLORS[a] for a in ALGOS], alpha=al, edgecolor="black", linewidth=0.75, hatch=ht
    )
    for r in bars:
        h = r.get_height()
        if not np.isnan(h):
            ax.annotate(f"{h:.0f}%", xy=(r.get_x() + r.get_width()/2, h),
                        xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom",
                        fontsize=6.5, fontweight="bold" if tk == "mirror" else "normal")

ax.set_title("(a) Tasa de Éxito (N = 100, inicio aleatorio)", pad=8)
ax.set_ylabel("Episodios Completados (%)")
ax.set_xticks(x)
ax.set_xticklabels(LABELS_SHORT)
ax.set_ylim(0, 118)

# PANEL (b): Distancia Media Recorrida (Puntos de control / 26)
ax = axes[0, 1]
for tk, off, al, ht in zip(track_keys, offsets, alphas, hatches):
    bars = ax.bar(
        x + off, data[tk]["ckpt_m"], width,
        yerr=data[tk]["ckpt_sd"], capsize=2.2, error_kw={"elinewidth": 0.75},
        color=[COLORS[a] for a in ALGOS], alpha=al, edgecolor="black", linewidth=0.75, hatch=ht
    )
    for r, sd in zip(bars, data[tk]["ckpt_sd"]):
        h = r.get_height()
        if not np.isnan(h):
            ax.annotate(f"{h:.1f}", xy=(r.get_x() + r.get_width()/2, h + sd),
                        xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom",
                        fontsize=6.2)

ax.axhline(26, color="#333333", linestyle=":", linewidth=1.1, label="Meta (26)")
ax.axhline(12, color="#666666", linestyle="--", linewidth=0.9, label="1 Vuelta (12)")
ax.set_title("(b) Distancia Recorrida (Puntos de control ± DE)", pad=8)
ax.set_ylabel("Puntos de Control Alcanzados")
ax.set_xticks(x)
ax.set_xticklabels(LABELS_SHORT)
ax.set_ylim(0, 36.5)
ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)

# PANEL (c): Recompensa Acumulada (Media ± DE)
ax = axes[1, 0]
for tk, off, al, ht in zip(track_keys, offsets, alphas, hatches):
    bars = ax.bar(
        x + off, data[tk]["rew_m"], width,
        yerr=data[tk]["rew_sd"], capsize=2.2, error_kw={"elinewidth": 0.75},
        color=[COLORS[a] for a in ALGOS], alpha=al, edgecolor="black", linewidth=0.75, hatch=ht
    )
    for r, sd in zip(bars, data[tk]["rew_sd"]):
        h = r.get_height()
        if not np.isnan(h):
            y_pos = h + sd if h >= 0 else h - sd
            va = "bottom" if h >= 0 else "top"
            dy = 2.5 if h >= 0 else -2.5
            ax.annotate(f"{h:.0f}", xy=(r.get_x() + r.get_width()/2, y_pos),
                        xytext=(0, dy), textcoords="offset points", ha="center", va=va,
                        fontsize=6.1)

ax.axhline(0, color="#444444", linewidth=0.7)
ax.set_title("(c) Recompensa Acumulada (Media ± DE)", pad=8)
ax.set_ylabel("Recompensa Total")
ax.set_xticks(x)
ax.set_xticklabels(LABELS_SHORT)
ax.set_ylim(-35, 515)

# PANEL (d): Tiempo por Vuelta Completada (Vuelta 1 y Vuelta 2 en los 3 circuitos)
ax = axes[1, 1]
x_groups = np.arange(6)
group_labels = [
    "Entren.\nV1", "Entren.\nV2",
    "T/J\nV1", "T/J\nV2",
    "Espejo\nV1", "Espejo\nV2",
]

bar_w = 0.16
for idx, algo in enumerate(ALGOS):
    vals = [
        data["train"]["lap1_m"][idx], data["train"]["lap2_m"][idx],
        data["tj"]["lap1_m"][idx],    data["tj"]["lap2_m"][idx],
        data["mirror"]["lap1_m"][idx], data["mirror"]["lap2_m"][idx],
    ]
    errs = [
        data["train"]["lap1_sd"][idx], data["train"]["lap2_sd"][idx],
        data["tj"]["lap1_sd"][idx],    data["tj"]["lap2_sd"][idx],
        data["mirror"]["lap1_sd"][idx], data["mirror"]["lap2_sd"][idx],
    ]
    offset = (idx - 2.0) * bar_w
    bars = ax.bar(
        x_groups + offset, vals, bar_w, yerr=errs, capsize=1.6,
        error_kw={"elinewidth": 0.65},
        label=algo, color=COLORS[algo], edgecolor="black", linewidth=0.65
    )
    for b, v, sd in zip(bars, vals, errs):
        if not np.isnan(v):
            ax.annotate(f"{v:.1f}s", xy=(b.get_x() + b.get_width()/2, v + sd),
                        xytext=(0, 2.0), textcoords="offset points",
                        ha="center", va="bottom", fontsize=5.6, rotation=90)

ax.set_title("(d) Tiempo por Vuelta Completada", pad=8)
ax.set_ylabel("Tiempo de Simulación (s)")
ax.set_xticks(x_groups)
ax.set_xticklabels(group_labels)
ax.set_ylim(0, 62)
ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.6)

plt.savefig("figura_comparativa_randinit_ieee.png", bbox_inches="tight", dpi=300)
plt.savefig("figura_comparativa_randinit_ieee.pdf", bbox_inches="tight")
print("Figuras generadas: 'figura_comparativa_randinit_ieee.png' y 'figura_comparativa_randinit_ieee.pdf'.")
plt.show()