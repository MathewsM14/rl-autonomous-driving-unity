# Q-Learning frente a Deep Q-Network, Double DQN y Optimización Segura (DQN-SPOM) en Conducción Autónoma Simulada

**Autores:** Mathews Josep Marquez Martinez y Juan Pablo Hoyos Sánchez  
**Institución:** Ingeniería Mecatrónica — Universidad Nacional de Colombia, Sede de La Paz  
**Año:** 2026  

---

## Resumen del Proyecto
Este repositorio contiene la implementación experimental, los pesos entrenados, los conjuntos de métricas y los scripts reproducibles de un estudio comparativo entre cuatro enfoques de Aprendizaje por Refuerzo (RL) aplicados a navegación vehicular autónoma en **Unity ML-Agents**:
1. **Q-Learning Tabular (QL):** Cuantización no uniforme del espacio de observación ($\mathcal{S}_{\text{disc}} = 2\,430$ estados, $12\,150$ celdas), tabla inicializada en ceros (`np.zeros`, `float32`) con desempate determinista mediante `np.argmax` ($a_0$, $-30^\circ$).
2. **Deep Q-Network Base (DQN):** Aproximación funcional continua mediante perceptrón multicapa (MLP) `[7, 128, 128, 5]`, memoria de repetición (*Replay Buffer*) uniforme de $50\,000$ transiciones y red objetivo (*Target Network*).
3. **Double DQN (DDQN):** Desacoplamiento entre la selección y la evaluación de la acción siguiente para mitigar la sobreestimación de valores $Q$ en maniobras cerradas.
4. **DQN-SPOM (Propuesto):** Arquitectura de doble cabeza ($Q_r(s,a)$ para recompensa y $Q_h(s,a)$ para riesgo de colisión/detención usando el indicador binario $c_t$ separado de la terminación por éxito o *timeout*), umbral dinámico $\zeta(s) = \min_{a'} Q_h(s,a') + \zeta_m$ ($\zeta_m = 0{,}08$, $\beta_{\text{pol}} = 60$) y muestreo priorizado por error TD de seguridad (SPOM-PER).

---

## Formulación del Proceso de Decisión de Markov (MDP)
- **Espacio de Estados ($\mathcal{S} \in \mathbb{R}^7$):** 5 distancias normalizadas de sensores de lanzamiento de rayos (*raycast*) frontales ($\phi \in \{-60^\circ, -30^\circ, 0^\circ, +30^\circ, +60^\circ\}$, alcance máximo $25\text{ m}$), velocidad lineal normalizada $v_t \in [0,1]$ ($v_{\max} = 20\text{ m/s}$) y error angular respecto al eje del carril $\psi_t \in [-1,1]$.
- **Espacio de Acciones ($|\mathcal{A}| = 5$):** Giro fuerte izquierda ($a_0: -30^\circ$), giro suave izquierda ($a_1: -15^\circ$), avance recto ($a_2: 0^\circ$), giro suave derecha ($a_3: +15^\circ$) y giro fuerte derecha ($a_4: +30^\circ$).
- **Paso de Control:** $\Delta t = 0{,}10\text{ s}$ (`FixedDeltaTime = 0.02 s`, `DecisionPeriod = 5`), factor de descuento $\gamma = 0{,}99$, horizonte $T_{\max} = 1500$ pasos (150 s) y meta de 26 puntos de control.

---

## Resultados Principales (Evaluación Determinista $\epsilon = 0,\; N = 100$ episodios)

### 1. Evaluación Nominal (sin perturbación inicial)
| Escenario | Algoritmo | Éxito | Choques | Recompensa ($\mu \pm \sigma$) | Puntos de control (/26) | Vuelta 1 (s) | Vuelta 2 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Entrenamiento** | Q-Learning Tabular | 92,0 % | 8,0 % | $275{,}59 \pm 35{,}08$ | $25{,}28 \pm 2{,}67$ | $25{,}31 \pm 0{,}51$ ($n=99$) | $21{,}10 \pm 0{,}51$ ($n=92$) |
| **Entrenamiento** | DQN Base | 54,0 % | 46,0 % | $215{,}84 \pm 90{,}93$ | $20{,}38 \pm 7{,}26$ | **$20{,}45 \pm 0{,}19$** ($n=78$) | **$17{,}51 \pm 0{,}24$** ($n=54$) |
| **Entrenamiento** | Double DQN (DDQN) | **99,0 %** | **1,0 %** | $289{,}23 \pm 14{,}24$ | $25{,}89 \pm 1{,}10$ | $23{,}01 \pm 0{,}34$ ($n=100$) | $21{,}74 \pm 0{,}36$ ($n=99$) |
| **Entrenamiento** | DQN-SPOM (sin pol.) | **99,0 %** | **1,0 %** | **$291{,}46 \pm 8{,}80$** | **$25{,}94 \pm 0{,}60$** | $22{,}68 \pm 0{,}27$ ($n=100$) | $21{,}34 \pm 0{,}30$ ($n=99$) |
| **Entrenamiento** | **DQN-SPOM (con pol.)** | 97,0 % | 3,0 % | $289{,}67 \pm 15{,}12$ | $25{,}82 \pm 1{,}03$ | $22{,}69 \pm 0{,}28$ ($n=100$) | $21{,}29 \pm 0{,}31$ ($n=97$) |
| **T/J (Inédito)** | Q-Learning Tabular | 8,0 % | 90,0 %* | $156{,}58 \pm 121{,}55$ | $12{,}16 \pm 8{,}27$ | $45{,}51 \pm 3{,}11$ ($n=56$) | $40{,}38 \pm 1{,}59$ ($n=17$) |
| **T/J (Inédito)** | DQN Base | 0,0 % | 100,0 % | $11{,}71 \pm 5{,}58$ | $2{,}06 \pm 0{,}42$ | — | — |
| **T/J (Inédito)** | Double DQN (DDQN) | 0,0 % | 100,0 % | $47{,}20 \pm 26{,}56$ | $4{,}63 \pm 2{,}02$ | — | — |
| **T/J (Inédito)** | DQN-SPOM (sin pol.) | **100,0 %** | **0,0 %** | $374{,}03 \pm 0{,}28$ | **$26{,}00 \pm 0{,}00$** | **$38{,}65 \pm 0{,}33$** ($n=100$) | $37{,}66 \pm 0{,}28$ ($n=100$) |
| **T/J (Inédito)** | **DQN-SPOM (con pol.)** | **100,0 %** | **0,0 %** | **$374{,}04 \pm 0{,}26$** | **$26{,}00 \pm 0{,}00$** | **$38{,}65 \pm 0{,}36$** ($n=100$) | **$37{,}60 \pm 0{,}31$** ($n=100$) |
| **T/J Reflejado** | Q-Learning Tabular | 28,0 % | 72,0 % | $169{,}99 \pm 140{,}66$ | $13{,}09 \pm 9{,}33$ | $41{,}38 \pm 0{,}88$ ($n=48$) | $36{,}70 \pm 0{,}85$ ($n=28$) |
| **T/J Reflejado** | DQN Base | 0,0 % | 100,0 % | $-8{,}30 \pm 0{,}09$ | $0{,}00 \pm 0{,}00$ | — | — |
| **T/J Reflejado** | Double DQN (DDQN) | 0,0 % | 100,0 % | $12{,}37 \pm 0{,}23$ | $2{,}00 \pm 0{,}00$ | — | — |
| **T/J Reflejado** | DQN-SPOM (sin pol.) | **100,0 %** | **0,0 %** | $373{,}31 \pm 0{,}32$ | **$26{,}00 \pm 0{,}00$** | $37{,}15 \pm 0{,}48$ ($n=100$) | $36{,}21 \pm 0{,}53$ ($n=100$) |
| **T/J Reflejado** | **DQN-SPOM (con pol.)** | **100,0 %** | **0,0 %** | **$373{,}34 \pm 0{,}37$** | **$26{,}00 \pm 0{,}00$** | **$37{,}09 \pm 0{,}44$** ($n=100$) | **$36{,}10 \pm 0{,}53$** ($n=100$) |

*\*En los registros CSV, `CHOQUE` agrupa tanto colisiones con muros ($r_t = -15{,}0$) como detenciones por baja velocidad sostenida ($r_t = -5{,}0$, $c_t = 1$). El 2,0 % restante de Q-Learning en T/J (2 episodios) corresponde a terminaciones anticipadas sin colisión (`TERMINAL`, no *timeout*) en el punto de control 11.*

### 2. Robustez con Condiciones Iniciales Aleatorias (`randinit`: $\pm 1{,}5\text{ m}$, $\pm 10^\circ$, semilla 42) y Circuito T/J Reflejado
| Escenario | Algoritmo | Éxito | Choques | Recompensa ($\mu \pm \sigma$) | Puntos de control (/26) | Vuelta 1 (s) | Vuelta 2 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Entrenamiento** | Q-Learning Tabular | 85,0 % | 15,0 % | $266{,}35 \pm 51{,}09$ | $24{,}60 \pm 3{,}95$ | $25{,}21 \pm 0{,}64$ ($n=96$) | $21{,}10 \pm 0{,}53$ ($n=85$) |
| **Entrenamiento** | DQN Base | 49,0 % | 51,0 % | $196{,}18 \pm 105{,}41$ | $18{,}68 \pm 8{,}64$ | **$20{,}62 \pm 0{,}49$** ($n=71$) | **$17{,}53 \pm 0{,}24$** ($n=50$) |
| **Entrenamiento** | Double DQN (DDQN) | **98,0 %** | **2,0 %** | $288{,}04 \pm 20{,}73$ | **$25{,}81 \pm 1{,}62$** | $23{,}16 \pm 0{,}41$ ($n=99$) | $21{,}76 \pm 0{,}37$ ($n=98$) |
| **Entrenamiento** | DQN-SPOM (sin pol.) | **98,0 %** | **2,0 %** | **$288{,}38 \pm 30{,}84$** | $25{,}69 \pm 2{,}57$ | $22{,}68 \pm 0{,}28$ ($n=99$) | $21{,}36 \pm 0{,}31$ ($n=98$) |
| **Entrenamiento** | **DQN-SPOM (con pol.)** | 97,0 % | 3,0 % | $287{,}53 \pm 31{,}97$ | $25{,}63 \pm 2{,}63$ | $22{,}64 \pm 0{,}30$ ($n=99$) | $21{,}36 \pm 0{,}27$ ($n=97$) |
| **T/J (Inédito)** | Q-Learning Tabular | 9,0 % | 88,0 %** | $160{,}85 \pm 117{,}62$ | $12{,}48 \pm 7{,}96$ | $45{,}69 \pm 3{,}19$ ($n=55$) | $39{,}65 \pm 0{,}79$ ($n=17$) |
| **T/J (Inédito)** | DQN Base | 0,0 % | 100,0 % | $9{,}59 \pm 6{,}92$ | $1{,}87 \pm 0{,}63$ | — | — |
| **T/J (Inédito)** | Double DQN (DDQN) | 0,0 % | 100,0 % | $46{,}88 \pm 25{,}72$ | $4{,}59 \pm 1{,}99$ | — | — |
| **T/J (Inédito)** | DQN-SPOM (sin pol.) | **100,0 %** | **0,0 %** | $374{,}09 \pm 0{,}25$ | **$26{,}00 \pm 0{,}00$** | $38{,}78 \pm 0{,}32$ ($n=100$) | **$37{,}60 \pm 0{,}31$** ($n=100$) |
| **T/J (Inédito)** | **DQN-SPOM (con pol.)** | **100,0 %** | **0,0 %** | **$374{,}10 \pm 0{,}28$** | **$26{,}00 \pm 0{,}00$** | **$38{,}77 \pm 0{,}33$** ($n=100$) | $37{,}61 \pm 0{,}26$ ($n=100$) |
| **T/J Reflejado** | Q-Learning Tabular | 22,0 % | 78,0 % | $152{,}16 \pm 134{,}92$ | $11{,}93 \pm 8{,}98$ | $42{,}45 \pm 1{,}66$ ($n=43$) | $36{,}45 \pm 0{,}69$ ($n=22$) |
| **T/J Reflejado** | DQN Base | 0,0 % | 100,0 % | $-6{,}47 \pm 2{,}92$ | $0{,}30 \pm 0{,}46$ | — | — |
| **T/J Reflejado** | Double DQN (DDQN) | 0,0 % | 100,0 % | $12{,}42 \pm 0{,}20$ | $2{,}00 \pm 0{,}00$ | — | — |
| **T/J Reflejado** | DQN-SPOM (sin pol.) | 79,0 % | 21,0 % | $293{,}82 \pm 154{,}37$ | $20{,}64 \pm 10{,}45$ | **$37{,}18 \pm 0{,}51$** ($n=79$) | $36{,}25 \pm 0{,}47$ ($n=79$) |
| **T/J Reflejado** | **DQN-SPOM (con pol.)** | **84,0 %** | **16,0 %** | **$312{,}49 \pm 139{,}37$** | **$21{,}90 \pm 9{,}44$** | $37{,}27 \pm 0{,}57$ ($n=84$) | **$36{,}12 \pm 0{,}55$** ($n=84$) |

*\*\*El 3,0 % restante de Q-Learning en T/J perturbado (3 episodios) corresponde a eventos `TERMINAL` (no *timeout*) en el punto de control 11. En `T/J Reflejado`, dado que ambas variantes de DQN-SPOM alcanzan **100,0 %** bajo salida nominal, la caída a 84,0 % / 79,0 % bajo `randinit` se debe a colisiones inducidas por el desplazamiento lateral inicial en los puntos de control 0 y 1, y no a un sesgo direccional de la política.*

---

## Entorno y Reproducibilidad
- **Software:** Unity 6 (`6000.6.0f1`, DX11), `mlagents-envs` v1.1.0, Python 3.10.11, PyTorch 2.14.1, Windows 11 Pro.
- **Hardware:** AMD Ryzen 5 4600H (6C/12T), 16 GB RAM DDR4 3200 MHz, AMD Radeon Graphics (Vega), SSD NVMe 512 GB.
- **Modelos seleccionados (ventana móvil $W=50$):** Q-Learning (ep. 2481), DQN (ep. 3295), DDQN (ep. 4859) y DQN-SPOM (ep. 3990).

---

## Guía de Ejecución

1. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt

2. **Ejecutar demostración visual interactiva (en vivo):**
   ```bash
   python src/demo_sustentacion.py
   
3. **Reproducir evaluación estadística (N = 100 episodios):**
   ```bash
   python src/eval_models.py
   
4. **Regenerar gráficas científicas en formato IEEE:**
   ```bash
   python src/plot_training.py
   python src/plot_evaluation.py
