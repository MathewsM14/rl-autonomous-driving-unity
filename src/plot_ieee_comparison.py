import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ==============================================================================
# 1. CONFIGURACIÓN DE ESTILO CIENTÍFICO IEEE (PANTALLA 100 DPI / EXPORT 300 DPI)
# ==============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 100,   # Evita solapamiento en la ventana interactiva de Windows
    "savefig.dpi": 300,  # Exportación de alta resolución para IEEE
})

COLORS = {
    "Q-Learning Tabular": "#0072B2",  # Azul
    "DQN Base": "#D55E00",            # Naranja
    "DQN-SPOM (Seguro)": "#009E73",   # Verde esmeralda
}

LABELS_SHORT = ["Q-Learning\nTabular", "DQN Base", "DQN-SPOM\n(Propuesto)"]
ALGOS = ["Q-Learning Tabular", "DQN Base", "DQN-SPOM (Seguro)"]

# ==============================================================================
# 2. CARGA DESDE CSV ESTÁNDAR (CON RESPALDO DE LOS VALORES EXACTOS OBTENIDOS)
# ==============================================================================
fallback_data = {
    "train": {
        "success": [92.0, 54.0, 99.0],
        "crash":   [8.0, 46.0, 1.0],
        "rew_m":   [275.59, 215.84, 290.05],
        "rew_sd":  [35.08, 90.93, 22.50],
        "ckpt_m":  [25.28, 20.38, 25.82],
        "ckpt_sd": [2.67, 7.26, 1.80],
        "lap1_m":  [25.31, 20.45, 22.67],
        "lap1_sd": [0.51, 0.19, 0.29],
        "lap2_m":  [21.10, 17.51, 21.36],
        "lap2_sd": [0.51, 0.24, 0.32],
    },
    "tj": {
        "success": [8.0, 0.0, 100.0],
        "crash":   [90.0, 100.0, 0.0],
        "rew_m":   [156.58, 11.71, 374.06],
        "rew_sd":  [121.55, 5.58, 0.30],
        "ckpt_m":  [12.16, 2.06, 26.00],
        "ckpt_sd": [8.27, 0.42, 0.00],
        "lap1_m":  [45.51, np.nan, 38.73],
        "lap1_sd": [3.11, np.nan, 0.32],
        "lap2_m":  [40.38, np.nan, 37.61],
        "lap2_sd": [1.59, np.nan, 0.28],
    }
}


def parse_float(val):
    if val is None or str(val).strip() in ("", "N/A", "nan", "NaN", "-1", "-1.0"):
        return np.nan
    return float(str(val).replace("%", "").strip())


def load_summary_csv(filepath, default_dict):
    if not os.path.exists(filepath):
        return default_dict
    parsed = {k: list(v) for k, v in default_dict.items()}
    with open(filepath, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            algo_name = row.get("algorithm") or row.get("Algoritmo") or ""
            for idx, target_algo in enumerate(ALGOS):
                if target_algo.split()[0].lower() in algo_name.lower() and (
                    ("spom" in target_algo.lower()) == ("spom" in algo_name.lower())
                ):
                    if "success_rate" in row:
                        parsed["success"][idx] = parse_float(row["success_rate"])
                    if "crash_rate" in row:
                        parsed["crash"][idx] = parse_float(row["crash_rate"])
                    if "reward_mean" in row:
                        parsed["rew_m"][idx] = parse_float(row["reward_mean"])
                    if "reward_std" in row:
                        parsed["rew_sd"][idx] = parse_float(row["reward_std"])
                    if "checkpoints_mean" in row:
                        parsed["ckpt_m"][idx] = parse_float(row["checkpoints_mean"])
                    if "checkpoints_std" in row:
                        parsed["ckpt_sd"][idx] = parse_float(row["checkpoints_std"])
                    if "lap1_mean" in row:
                        parsed["lap1_m"][idx] = parse_float(row["lap1_mean"])
                    if "lap1_std" in row:
                        parsed["lap1_sd"][idx] = parse_float(row["lap1_std"])
                    if "lap2_mean" in row:
                        parsed["lap2_m"][idx] = parse_float(row["lap2_mean"])
                    if "lap2_std" in row:
                        parsed["lap2_sd"][idx] = parse_float(row["lap2_std"])
    return parsed


data = {
    "train": load_summary_csv("eval_summary_100ep_pista_original.csv", fallback_data["train"]),
    "tj": load_summary_csv("eval_summary_100ep_pista_8.csv", fallback_data["tj"]),
}

# ==============================================================================
# 3. CONSTRUCCIÓN DE LA FIGURA MULTI-PANEL (2x2) SIN SOLAPAMIENTOS
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
plt.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.08, wspace=0.26, hspace=0.42)

# Leyenda global superior compartida para los paneles (a), (b) y (c)
legend_tracks = [
    Patch(facecolor="#777777", alpha=0.55, edgecolor="black", label="Pista de Entrenamiento (Barras lisas)"),
    Patch(facecolor="#777777", alpha=1.0, edgecolor="black", hatch="//", label="Pista Inédita T/J - Zero-Shot (Barras rayadas)"),
]
fig.legend(
    handles=legend_tracks, loc="upper center", bbox_to_anchor=(0.5, 0.945),
    ncol=2, frameon=True, facecolor="#F8F9FA", edgecolor="#CCCCCC", fontsize=8.5
)

x = np.arange(len(ALGOS))
width = 0.34

# ------------------------------------------------------------------------------
# PANEL (a): Tasa de Éxito (%)
# ------------------------------------------------------------------------------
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
    ax.annotate(f"{h:.0f}%", xy=(r.get_x() + r.get_width()/2, h),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.8)
for r in rects2:
    h = r.get_height()
    ax.annotate(f"{h:.0f}%", xy=(r.get_x() + r.get_width()/2, h),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold")

# ------------------------------------------------------------------------------
# PANEL (b): Distancia Media Recorrida (Checkpoints / 26)
# ------------------------------------------------------------------------------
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

ax.set_title("(b) Distancia Recorrida (Checkpoints ± DE)", pad=8)
ax.set_ylabel("Checkpoints Alcanzados")
ax.set_xticks(x)
ax.set_xticklabels(LABELS_SHORT)
ax.set_ylim(0, 34.5)

for r, sd in zip(r_ck1, data["train"]["ckpt_sd"]):
    h = r.get_height()
    ax.annotate(f"{h:.1f}", xy=(r.get_x() + r.get_width()/2, h + sd),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
for r, sd in zip(r_ck2, data["tj"]["ckpt_sd"]):
    h = r.get_height()
    ax.annotate(f"{h:.1f}", xy=(r.get_x() + r.get_width()/2, h + sd),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                fontsize=7.5, fontweight="bold")

ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)

# ------------------------------------------------------------------------------
# PANEL (c): Recompensa Acumulada (Media ± DE)
# ------------------------------------------------------------------------------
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
    ax.annotate(f"{h:.1f}", xy=(r.get_x() + r.get_width()/2, h + sd),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
for r, sd in zip(r_rw2, data["tj"]["rew_sd"]):
    h = r.get_height()
    ax.annotate(f"{h:.1f}", xy=(r.get_x() + r.get_width()/2, h + sd),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                fontsize=7.5, fontweight="bold")

# ------------------------------------------------------------------------------
# PANEL (d): Compromiso Seguridad–Velocidad (Tiempos de Vuelta 1 y 2)
# ------------------------------------------------------------------------------
ax = axes[1, 1]

x_groups = np.arange(4)
group_labels = [
    "Entren.\nVuelta 1",
    "Entren.\nVuelta 2",
    "Inédita (T/J)\nVuelta 1",
    "Inédita (T/J)\nVuelta 2"
]

bar_w = 0.25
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
    offset = (idx - 1) * bar_w
    bars = ax.bar(
        x_groups + offset, vals, bar_w, yerr=errs, capsize=2.2,
        label=algo, color=COLORS[algo], edgecolor="black", linewidth=0.8
    )
    for b, v, sd in zip(bars, vals, errs):
        if not np.isnan(v):
            ax.annotate(f"{v:.1f}s", xy=(b.get_x() + b.get_width()/2, v + sd),
                        xytext=(0, 2.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.6)

ax.text(2.5, 4.0, "DQN Base en Pista T/J:\n0% éxito (N/A)", ha="center", va="bottom",
        fontsize=7.0, color=COLORS["DQN Base"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F0", edgecolor=COLORS["DQN Base"], lw=0.8))

ax.set_title("(d) Tiempo por Vuelta Completada", pad=8)
ax.set_ylabel("Tiempo de Simulación (s)")
ax.set_xticks(x_groups)
ax.set_xticklabels(group_labels)
ax.set_ylim(0, 62)
ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)

fig.suptitle(
    "Evaluación Comparativa y Generalización Zero-Shot: Q-Learning vs. DQN vs. DQN-SPOM",
    fontsize=11.5, fontweight="bold", y=0.985
)

plt.savefig("figura_comparativa_ieee.png", bbox_inches="tight", dpi=300)
plt.savefig("figura_comparativa_ieee.pdf", bbox_inches="tight")
print("Figuras generadas: 'figura_comparativa_ieee.png' y 'figura_comparativa_ieee.pdf'.")
plt.show()