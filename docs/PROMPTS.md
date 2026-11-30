```markdown
# Registro de Ingeniería de Prompts (Desarrollo Asistido por IA)

De acuerdo con los lineamientos de transparencia académica del curso de Inteligencia Artificial, se documentan las interacciones y *prompts* clave empleados como herramienta de apoyo durante el diseño, depuración, análisis estadístico y edición científica del proyecto.

---

## 1. Diseño del Entorno MDP e Integración Unity ML-Agents
* **Propósito:** Estandarizar la extracción del vector de observación continuo $s_t \in \mathbb{R}^7$ a partir de sensores *raycast* y variables cinemáticas de Unity, garantizando condiciones idénticas para los tres algoritmos.
* **Prompt representativo:**
  > *"Necesito conectar un entorno compilado de Unity ML-Agents con Python usando `UnityEnvironment` y `EngineConfigurationChannel` para entrenar agentes de conducción autónoma bajo un mismo MDP: 5 rayos de distancia normalizados, velocidad y error angular ($\mathbb{R}^7$), 5 acciones discretas, paso físico $\Delta t = 0.02\text{ s}$ con `DecisionPeriod=5` y criterio de parada en 26 checkpoints (2 vueltas + 2 checkpoints) o 1,500 pasos máximos."*

## 2. Implementación Comparativa: Q-Learning Tabular, DQN Base y DQN-SPOM
* **Propósito:** Construir los scripts de entrenamiento (`train_qlearning.py`, `train_dqn.py`, `train_dqn_spom.py`) con criterio homogéneo de selección por ventana móvil ($W=50$) y decaimiento sincronizado de $\epsilon$ y tasa de aprendizaje.
* **Prompt representativo:**
  > *"Implementa en PyTorch una arquitectura DQN de doble cabeza (`SPOM_DQN`) con extractor compartido `[7, 128, 128]`, cabeza de recompensa lineal $Q_r(s,a)$ y cabeza de seguridad sigmoide $Q_h(s,a) \in [0,1]$, aplicando filtro de polarización $Q_{\text{pol}}(s,a) = Q_r(s,a) - \beta_{\text{pol}} \max(0, Q_h(s,a) - \zeta(s))$ y un Replay Buffer priorizado por error TD de seguridad con recocido de Importance Sampling ($\beta_{\text{IS}}: 0.4 \to 1.0$)."*

## 3. Protocolo de Evaluación Determinista y Generalización *Zero-Shot*
* **Propósito:** Separar la fase de entrenamiento de una evaluación determinista ($\epsilon=0$, $N=100$ episodios) registrando tasas de éxito, colisiones y tiempos individuales por vuelta en la pista ovalada y en el circuito inédito en T/J.
* **Prompt representativo:**
  > *"Crea un script de evaluación determinista (`eval_models.py`) que cargue `best_q_table.npy`, `best_dqn_model.pth` y `best_dqn_spom_model.pth` con $\epsilon=0$, ejecute 100 episodios de prueba con semilla fija y exporte a CSV la tasa de éxito libre de colisiones, tasa de choques, recompensa media $\pm$ desviación estándar y tiempos separados para Vuelta 1 y Vuelta 2."*

## 4. Visualización Científica y Edición en Formato IEEE (`IEEEtran`)
* **Propósito:** Generar figuras vectoriales de alta resolución (300 DPI) con paleta accesible (Okabe-Ito) y estructurar el manuscrito en LaTeX (`IEEEtran`) incluyendo diagrama en bloques TikZ.
* **Prompt representativo:**
  > *"Genera scripts en Matplotlib con estilo tipográfico IEEE para graficar la dinámica de aprendizaje en 5,000 episodios (media móvil de 50 episodios) y la comparativa de barras entre pista de entrenamiento y pista inédita T/J (zero-shot), evitando solapamiento de etiquetas."*

## 5. Script de Demostración Visual en Tiempo Real
* **Propósito:** Disponer de una interfaz interactiva en consola (`demo_sustentacion.py`) para ejecutar los tres modelos en modo ventana (`time_scale=1.0`) y visualizar la activación del filtro de seguridad en tiempo real.
* **Prompt representativo:**
  > *"Desarrolla un script ligero sin guardado de registros para ejecutar en tiempo real (`time_scale=1.0`, modo ventana `1024x640`) los tres modelos entrenados en ambas pistas de Unity, mostrando en consola cada checkpoint alcanzado y cuándo se activa el filtro de riesgo de DQN-SPOM."*