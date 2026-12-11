# Q-Learning frente a Deep Q-Network, Double DQN y Optimización Segura (DQN-SPOM) en Conducción Autónoma Simulada

**Autores:** Mathews Josep Marquez Martinez, Abraham José Gómez Sarmiento y Juan Pablo Hoyos Sánchez  
**Institución:** Ingeniería Mecatrónica — Universidad Nacional de Colombia, Sede de La Paz  
**Año:** 2026  

---

## Resumen del Proyecto
Este repositorio contiene la implementación experimental, los pesos entrenados, los conjuntos de métricas y los scripts reproducibles de un estudio comparativo entre cuatro enfoques de Aprendizaje por Refuerzo (RL) aplicados a navegación vehicular autónoma en **Unity ML-Agents**:
1. **Q-Learning Tabular (QL):** Cuantización no uniforme del espacio de observación ($\mathcal{S}_{\text{disc}} = 2\,430$ estados, $12\,150$ celdas).
2. **Deep Q-Network Base (DQN):** Aproximación funcional continua mediante perceptrón multicapa (MLP) `[7, 128, 128, 5]`, memoria de repetición (*Replay Buffer*) uniforme y red objetivo (*Target Network*).
3. **Double DQN (DDQN):** Desacoplamiento entre la selección y la evaluación de la acción siguiente para mitigar la sobreestimación de valores $Q$ en maniobras cerradas.
4. **DQN-SPOM (Propuesto):** Arquitectura unificada de doble cabeza ($Q_r(s,a)$ para recompensa y $Q_h(s,a)$ para riesgo acumulado de colisión) con filtro dinámico de seguridad $\zeta(s) = \min_{a'} Q_h(s,a') + \zeta_m$ y muestreo priorizado por error TD de seguridad (SPOM-PER).

---

## Formulación del Proceso de Decisión de Markov (MDP)
- **Espacio de Estados ($\mathcal{S} \in \mathbb{R}^7$):** 5 distancias normalizadas de sensores de lanzamiento de rayos (*raycast*) frontales ($\phi \in \{-60^\circ, -30^\circ, 0^\circ, +30^\circ, +60^\circ\}$), velocidad lineal normalizada $v_t \in [0,1]$ y error angular respecto al eje del carril $\psi_t \in [-1,1]$.
- **Espacio de Acciones ($|\mathcal{A}| = 5$):** Giro fuerte izquierda ($a_0$), giro suave izquierda ($a_1$), avance recto ($a_2$), giro suave derecha ($a_3$) y giro fuerte derecha ($a_4$).
- **Paso de Control:** $\Delta t = 0{,}10\text{ s}$ (`FixedDeltaTime = 0.02 s`, `DecisionPeriod = 5`), factor de descuento $\gamma = 0{,}99$.

---

## Resultados Principales (Evaluación Determinista $\epsilon = 0,\; N = 100$ episodios)

| Escenario | Algoritmo | Tasa de Éxito | Choques | Recompensa ($\mu \pm \sigma$) | Puntos de control (/26) | Vuelta 1 (s) | Vuelta 2 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pista Entrenamiento** | Q-Learning Tabular | 92,0 % | 8,0 % | $275{,}59 \pm 35{,}08$ | $25{,}28 \pm 2{,}67$ | $25{,}31 \pm 0{,}51$ | $21{,}10 \pm 0{,}51$ |
| **Pista Entrenamiento** | DQN Base | 54,0 % | 46,0 % | $215{,}84 \pm 90{,}93$ | $20{,}38 \pm 7{,}26$ | $20{,}45 \pm 0{,}19$ | $17{,}51 \pm 0{,}24$ |
| **Pista Entrenamiento** | Double DQN (DDQN) | 99,0 % | 1,0 % | $289{,}23 \pm 14{,}24$ | $25{,}89 \pm 1{,}10$ | $23{,}01 \pm 0{,}34$ | $21{,}74 \pm 0{,}36$ |
| **Pista Entrenamiento** | **DQN-SPOM (Propuesto)** | **99,0 %** | **1,0 %** | **$291{,}46 \pm 8{,}80$** | **$25{,}94 \pm 0{,}60$** | **$22{,}68 \pm 0{,}27$** | **$21{,}34 \pm 0{,}30$** |
| **Pista Inédita T/J (Sin reentrenamiento)** | Q-Learning Tabular | 8,0 % | 90,0 % | $156{,}58 \pm 121{,}55$ | $12{,}16 \pm 8{,}27$ | $45{,}51 \pm 3{,}11$ | $40{,}38 \pm 1{,}59$ |
| **Pista Inédita T/J (Sin reentrenamiento)** | DQN Base | 0,0 % | 100,0 % | $11{,}71 \pm 5{,}58$ | $2{,}06 \pm 0{,}42$ | N/A | N/A |
| **Pista Inédita T/J (Sin reentrenamiento)** | Double DQN (DDQN) | 0,0 % | 100,0 % | $47{,}20 \pm 26{,}56$ | $4{,}63 \pm 2{,}02$ | N/A | N/A |
| **Pista Inédita T/J (Sin reentrenamiento)** | **DQN-SPOM (Propuesto)** | **100,0 %** | **0,0 %** | **$374{,}03 \pm 0{,}28$** | **$26{,}00 \pm 0{,}00$** | **$38{,}65 \pm 0{,}33$** | **$37{,}66 \pm 0{,}28$** |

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
   python src/plot_training_ieee.py
   python src/plot_ieee_comparison.py
