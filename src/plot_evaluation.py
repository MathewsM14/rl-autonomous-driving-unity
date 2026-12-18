import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Fuentes ampliadas para mantener legibilidad al escalar en la página (layout 2x2 + 1)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12.5,
    "axes.labelsize": 13.0,    "xtick.labelsize": 11.0,
    "ytick.labelsize": 11.5,
    "legend.fontsize": 10.5,
    "savefig.dpi": 600,
})

COLORS = {
    "Q-Learning Tabular": "#0072B2",    # Azul
    "DQN Base": "#D55E00",              # Naranja
    "Double DQN (DDQN)": "#CC79A7",     # Magenta/Púrpura
    "DQN-SPOM (sin pol.)": "#56B4E9",   # Azul claro
    "DQN-SPOM (con pol.)": "#009E73",   # Verde esmeralda
}

ALGOS = [
    "Q-Learning Tabular",
    "DQN Base",
    "Double DQN (DDQN)",
    "DQN-SPOM (sin pol.)",
    "DQN-SPOM (con pol.)",
]

LABELS_SHORT = [
    "Q-Learning\nTabular",
    "DQN\nBase",
    "Double DQN\n(DDQN)",
    "DQN-SPOM\n(sin pol.)",
    "DQN-SPOM\n(con pol.)",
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

OUT_DIR = "figuras_evaluacion"
os.makedirs(OUT_DIR, exist_ok=True)

legend_tracks = [
    Patch(facecolor="#777777", alpha=0.45, edgecolor="black", label="Entren. (lisas)"),
    Patch(facecolor="#777777", alpha=0.85, edgecolor="black", hatch="//", label="T/J Inédita (//)"),
    Patch(facecolor="#777777", alpha=1.00, edgecolor="black", hatch="xx", label="T/J Reflejada (xx)"),
]

x = np.arange(len(ALGOS))
width = 0.27
offsets = [-width, 0.0, width]
track_keys = ["train", "tj", "mirror"]
alphas = [0.45, 0.85, 1.00]
hatches = ["", "//", "xx"]


def save_figure(fig, base_name):
    png_path = os.path.join(OUT_DIR, f"{base_name}.png")
    pdf_path = os.path.join(OUT_DIR, f"{base_name}.pdf")
    fig.savefig(png_path, bbox_inches="tight", dpi=600)
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Generado: {png_path} | {pdf_path}")


# -------------------------------------------------------------------------
# 1. Tasa de Éxito (%)
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 4.2))
for tk, off, al, ht in zip(track_keys, offsets, alphas, hatches):
    bars = ax.bar(
        x + off, data[tk]["success"], width,
        color=[COLORS[a] for a in ALGOS], alpha=al, edgecolor="black", linewidth=0.85, hatch=ht
    )
    for r in bars:
        h = r.get_height()
        if not np.isnan(h):
            ax.annotate(f"{h:.0f}%", xy=(r.get_x() + r.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8.6, fontweight="bold" if tk == "mirror" else "normal")

ax.set_ylabel("Episodios Completados (%)")
ax.set_xticks(x)
ax.set_xticklabels(LABELS_SHORT)
ax.set_ylim(0, 120)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)
ax.legend(handles=legend_tracks, loc="lower center", bbox_to_anchor=(0.5, 1.02),
          ncol=3, frameon=True, facecolor="#F8F9FA", edgecolor="#CCCCCC", fontsize=9.8)
save_figure(fig, "fig_eval_exito")


# -------------------------------------------------------------------------
# 2. Tasa de Choques (%)
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 4.2))
for tk, off, al, ht in zip(track_keys, offsets, alphas, hatches):
    bars = ax.bar(
        x + off, data[tk]["crash"], width,
        color=[COLORS[a] for a in ALGOS], alpha=al, edgecolor="black", linewidth=0.85, hatch=ht
    )
    for r in bars:
        h = r.get_height()
        if not np.isnan(h):
            ax.annotate(f"{h:.0f}%", xy=(r.get_x() + r.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8.6, fontweight="bold" if tk == "mirror" else "normal")

ax.set_ylabel("Episodios con Choque (%)")
ax.set_xticks(x)
ax.set_xticklabels(LABELS_SHORT)
ax.set_ylim(0, 120)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)
ax.legend(handles=legend_tracks, loc="lower center", bbox_to_anchor=(0.5, 1.02),
          ncol=3, frameon=True, facecolor="#F8F9FA", edgecolor="#CCCCCC", fontsize=9.8)
save_figure(fig, "fig_eval_choques")


# -------------------------------------------------------------------------
# 3. Distancia Media Recorrida (Puntos de control / 26)
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 4.2))
for tk, off, al, ht in zip(track_keys, offsets, alphas, hatches):
    bars = ax.bar(
        x + off, data[tk]["ckpt_m"], width,
        yerr=data[tk]["ckpt_sd"], capsize=2.8, error_kw={"elinewidth": 0.9},
        color=[COLORS[a] for a in ALGOS], alpha=al, edgecolor="black", linewidth=0.85, hatch=ht
    )
    for r, sd in zip(bars, data[tk]["ckpt_sd"]):
        h = r.get_height()
        if not np.isnan(h):
            ax.annotate(f"{h:.1f}", xy=(r.get_x() + r.get_width()/2, h + sd),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8.2)

line_meta = ax.axhline(26, color="#333333", linestyle=":", linewidth=1.3, label="Meta (26)")
line_v1 = ax.axhline(12, color="#666666", linestyle="--", linewidth=1.1, label="1 Vuelta (12)")
ax.set_ylabel("Puntos de Control Alcanzados")
ax.set_xticks(x)
ax.set_xticklabels(LABELS_SHORT)
ax.set_ylim(0, 39)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)
ax.legend(handles=legend_tracks + [line_meta, line_v1], loc="lower center",
          bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True,
          facecolor="#F8F9FA", edgecolor="#CCCCCC", fontsize=9.2)
save_figure(fig, "fig_eval_distancia")


# -------------------------------------------------------------------------
# 4. Recompensa Acumulada (Media ± DE)
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 4.2))
for tk, off, al, ht in zip(track_keys, offsets, alphas, hatches):
    bars = ax.bar(
        x + off, data[tk]["rew_m"], width,
        yerr=data[tk]["rew_sd"], capsize=2.8, error_kw={"elinewidth": 0.9},
        color=[COLORS[a] for a in ALGOS], alpha=al, edgecolor="black", linewidth=0.85, hatch=ht
    )
    for r, sd in zip(bars, data[tk]["rew_sd"]):
        h = r.get_height()
        if not np.isnan(h):
            y_pos = h + sd if h >= 0 else h - sd
            va = "bottom" if h >= 0 else "top"
            dy = 3 if h >= 0 else -3
            ax.annotate(f"{h:.0f}", xy=(r.get_x() + r.get_width()/2, y_pos),
                        xytext=(0, dy), textcoords="offset points", ha="center", va=va,
                        fontsize=8.0)

ax.axhline(0, color="#444444", linewidth=0.9)
ax.set_ylabel("Recompensa Total")
ax.set_xticks(x)
ax.set_xticklabels(LABELS_SHORT)
ax.set_ylim(-45, 530)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)
ax.legend(handles=legend_tracks, loc="lower center", bbox_to_anchor=(0.5, 1.02),
          ncol=3, frameon=True, facecolor="#F8F9FA", edgecolor="#CCCCCC", fontsize=9.8)
save_figure(fig, "fig_eval_recompensa")


# -------------------------------------------------------------------------
# 5. Tiempo por Vuelta Completada (Vuelta 1 y Vuelta 2 en los 3 circuitos)
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.0, 4.4))
x_groups = np.arange(6)
group_labels = [
    "Entren.\nV1", "Entren.\nV2",
    "T/J\nV1", "T/J\nV2",
    "Espejo\nV1", "Espejo\nV2",
]

bar_w = 0.165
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
        x_groups + offset, vals, bar_w, yerr=errs, capsize=2.0,
        error_kw={"elinewidth": 0.8},
        label=algo, color=COLORS[algo], edgecolor="black", linewidth=0.75
    )
    for b, v, sd in zip(bars, vals, errs):
        if not np.isnan(v):
            ax.annotate(f"{v:.1f}s", xy=(b.get_x() + b.get_width()/2, v + sd),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.8, rotation=90)

ax.set_ylabel("Tiempo de Simulación (s)")
ax.set_xticks(x_groups)
ax.set_xticklabels(group_labels)
ax.set_ylim(0, 64)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)
ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=9.2)
save_figure(fig, "fig_eval_tiempos")

print(f"\nListo. Todas las gráficas independientes se guardaron en '{OUT_DIR}/'.")