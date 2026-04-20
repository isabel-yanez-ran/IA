
"""
===============================================================================
  🧠 MINI NEURONA EN PYTHON - EXPLICADA PASO A PASO
  Clase de Inteligencia Artificial
===============================================================================

  ESCENARIO: Predecir si un estudiante APRUEBA o NO una materia
  basándonos en dos factores:
    - Horas de estudio por semana (0 a 10)
    - Porcentaje de asistencia a clase (0 a 100%)

  ¿Por qué este escenario?
  Porque es algo que los estudiantes entienden de inmediato.
  Intuitivamente sabemos que:
    - Más horas de estudio → más probabilidad de aprobar
    - Más asistencia → más probabilidad de aprobar
  La neurona va a APRENDER esa relación sola.
===============================================================================
"""

import math
import random

# ============================================================================
# PASO 1: DEFINIR LOS DATOS DE ENTRENAMIENTO
# ============================================================================
"""
¿Por qué necesitamos datos?
  Porque en Machine Learning la máquina APRENDE de ejemplos.
  No le decimos las reglas, le damos casos reales y ella
  descubre el patrón.

¿Por qué estos datos específicos?
  Elegimos 10 estudiantes con diferentes combinaciones:
  - Estudiantes "buenos" (muchas horas + alta asistencia) → aprobaron (1)
  - Estudiantes "malos" (pocas horas + baja asistencia) → reprobaron (0)
  - Estudiantes "intermedios" → para que la neurona aprenda el límite

¿Por qué la asistencia va de 0.0 a 1.0 y no de 0 a 100?
  Esto se llama NORMALIZACIÓN. Si dejamos las horas de 0-10
  y la asistencia de 0-100, la asistencia dominaría por ser
  números más grandes. Normalizando a 0-1 ambas entradas
  tienen un rango similar y la neurona aprende mejor.

  Formato: (horas_estudio, asistencia_normalizada, aprobó)
  El último valor es la ETIQUETA: 1 = aprobó, 0 = reprobó
"""

datos_entrenamiento = [
    # (horas, asistencia, aprobó?)
    (8,   0.90,  1),  
    (2,   0.30,  0),  
    (6,   0.70,  1),   
    (1,   0.20,  0),   
    (7,   0.85,  1),   
    (3,   0.40,  0),   
    (9,   0.95,  1),   
    (4,   0.50,  0),   
    (5,   0.60,  1),  
    (1,   0.10,  0),   ]

print("=" * 60)
print("  🧠 MINI NEURONA EN PYTHON")
print("  Predicción: ¿El estudiante aprueba o no?")
print("=" * 60)

print("\n📊 DATOS DE ENTRENAMIENTO:")
print(f"{'#':<4} {'Horas':<8} {'Asistencia':<12} {'¿Aprobó?':<10}")
print("-" * 36)
for i, (h, a, r) in enumerate(datos_entrenamiento):
    emoji = "✅ Sí" if r == 1 else "❌ No"
    print(f"{i+1:<4} {h:<8} {a*100:<12.0f}% {emoji}")


# ============================================================================
# PASO 2: DEFINIR LA FUNCIÓN SIGMOID
# ============================================================================
"""
¿Qué es sigmoid y por qué la necesitamos?

  La neurona calcula una suma ponderada (z) que puede dar
  CUALQUIER número: -50, 3.7, 1000, etc.

  Pero nosotros queremos una PROBABILIDAD entre 0 y 1:
    - 0.0 = 0% de probabilidad de aprobar
    - 0.5 = 50% (justo en el límite)
    - 1.0 = 100% de probabilidad de aprobar

  Sigmoid hace exactamente eso: comprime cualquier número
  al rango [0, 1].

  Fórmula: σ(z) = 1 / (1 + e^(-z))

  Ejemplos:
    sigmoid(-5)  = 0.007  → casi 0 (no aprueba)
    sigmoid(0)   = 0.5    → justo en el límite
    sigmoid(5)   = 0.993  → casi 1 (sí aprueba)
"""

def sigmoid(z):
    # Limitamos z para evitar overflow en e^(-z)
    z = max(-500, min(500, z))
    return 1 / (1 + math.exp(-z))

# Demostración de sigmoid
print("\n\n📈 PASO 2: FUNCIÓN SIGMOID")
print("Convierte cualquier número a un valor entre 0 y 1:\n")
for z_ejemplo in [-5, -2, 0, 2, 5]:
    resultado = sigmoid(z_ejemplo)
    barra = "█" * int(resultado * 30)
    print(f"  sigmoid({z_ejemplo:>3}) = {resultado:.4f}  {barra}")


# ============================================================================
# PASO 3: INICIALIZAR LA NEURONA
# ============================================================================
"""
¿Qué son los pesos y el bias?

  PESOS (w1, w2):
    Representan la IMPORTANCIA de cada entrada.
    - w1 = peso para "horas de estudio"
    - w2 = peso para "asistencia"
    Si w1 es grande → las horas de estudio importan mucho
    Si w1 es pequeño → las horas importan poco
    Si w1 es negativo → más horas = MENOS probabilidad (absurdo, pero posible)

  BIAS (b):
    Es un valor de ajuste, como un "umbral base".
    Piensa en él como la dificultad de la materia:
    - Bias muy negativo → materia difícil (cuesta aprobar)
    - Bias positivo → materia fácil (es fácil aprobar)

¿Por qué empezamos con valores aleatorios pequeños?
  - Si empezamos con 0, todos los pesos serían iguales y la neurona
    no sabría qué dirección tomar (simetría).
  - Valores pequeños (cercanos a 0) permiten que el gradiente
    funcione bien al inicio. Valores grandes pueden causar que
    sigmoid se "sature" (quede pegada en 0 o 1) y deje de aprender.
  - Usamos random entre -0.5 y 0.5 como punto de partida.
"""

# Semilla para reproducibilidad (siempre da los mismos "aleatorios")
random.seed(42)

w1 = random.uniform(-0.5, 0.5)   # Peso para horas de estudio
w2 = random.uniform(-0.5, 0.5)   # Peso para asistencia
b  = random.uniform(-0.5, 0.5)   # Bias

print("\n\n PASO 3: NEURONA INICIALIZADA (pesos aleatorios)")
print(f"  w1 (peso horas)      = {w1:.4f}")
print(f"  w2 (peso asistencia) = {w2:.4f}")
print(f"  b  (bias)            = {b:.4f}")
print("\n  La neurona NO sabe nada todavía. Estos valores son aleatorios.")


# ============================================================================
# PASO 4: FORWARD PASS (Hacer una predicción)
# ============================================================================
"""
¿Qué es el Forward Pass?

  Es el proceso de calcular la salida de la neurona.
  La información fluye "hacia adelante" (forward):

    Entradas → Suma Ponderada → Activación → Salida

  La fórmula completa:
    z = (x1 * w1) + (x2 * w2) + b     ← suma ponderada
    salida = sigmoid(z)                  ← función de activación

  Es como una receta:
    1. Toma cada ingrediente (entrada)
    2. Multiplícalo por su importancia (peso)
    3. Suma todo + un ajuste (bias)
    4. Pásalo por sigmoid para obtener una probabilidad
"""

def forward(x1, x2, w1, w2, b):
    """Calcula la predicción de la neurona"""
    z = (x1 * w1) + (x2 * w2) + b   # Suma ponderada
    prediccion = sigmoid(z)            # Activación
    return prediccion, z               # Retornamos ambos para ver el proceso

# Probemos con el primer estudiante ANTES de entrenar
horas, asistencia, real = datos_entrenamiento[0]
pred, z_val = forward(horas, asistencia, w1, w2, b)

print("\n\n🔄 PASO 4: FORWARD PASS (predicción con pesos aleatorios)")
print(f"\n  Estudiante 1: {horas} horas, {asistencia*100:.0f}% asistencia")
print(f"  Respuesta real: {'Aprueba' if real == 1 else 'No aprueba'}")
print(f"\n  Cálculo:")
print(f"    z = ({horas} × {w1:.4f}) + ({asistencia} × {w2:.4f}) + ({b:.4f})")
print(f"    z = {horas * w1:.4f} + {asistencia * w2:.4f} + {b:.4f}")
print(f"    z = {z_val:.4f}")
print(f"    sigmoid({z_val:.4f}) = {pred:.4f}")
print(f"\n  Predicción: {pred:.4f} → {'Aprueba' if pred >= 0.5 else 'No aprueba'}")
print(f"  {'¡Correcto!' if (pred >= 0.5) == (real == 1) else '¡Incorrecto! Necesita entrenamiento.'}")


# ============================================================================
# PASO 5: CALCULAR EL ERROR (LOSS)
# ============================================================================
"""
¿Qué es el Error / Loss?

  Mide qué tan EQUIVOCADA está la neurona.
  Usamos el Error Cuadrático Medio (MSE - Mean Squared Error):

    Error = (predicción - valor_real)²

  ¿Por qué elevamos al cuadrado?
    1. Para que el error siempre sea POSITIVO (no se cancelen errores)
    2. Penaliza más los errores grandes que los pequeños:
       - Error de 0.1 → 0.01 (chiquito, está bien)
       - Error de 0.9 → 0.81 (grande, hay que corregir mucho)
    3. Es derivable (necesario para backpropagation)

  El Loss total es el PROMEDIO de los errores de todos los ejemplos.
  Queremos que el loss baje lo más posible (idealmente cercano a 0).
"""

def calcular_loss(datos, w1, w2, b):
    """Calcula el error promedio de todos los datos"""
    total_error = 0
    for horas, asistencia, real in datos:
        pred, _ = forward(horas, asistencia, w1, w2, b)
        error = (pred - real) ** 2
        total_error += error
    return total_error / len(datos)

loss_inicial = calcular_loss(datos_entrenamiento, w1, w2, b)

print("\n\n📉 PASO 5: CALCULAR EL ERROR (LOSS)")
print(f"\n  Predicciones ANTES de entrenar:")
print(f"  {'#':<4} {'Horas':<7} {'Asist.':<8} {'Real':<6} {'Pred.':<8} {'Error²':<10}")
print(f"  {'-'*45}")

for i, (h, a, r) in enumerate(datos_entrenamiento):
    pred, _ = forward(h, a, w1, w2, b)
    error = (pred - r) ** 2
    emoji_real = "1" if r == 1 else "0"
    print(f"  {i+1:<4} {h:<7} {a:<8.2f} {emoji_real:<6} {pred:<8.4f} {error:<10.4f}")

print(f"\n  Loss promedio = {loss_inicial:.4f}")
print(f"  (Queremos que este número baje a casi 0)")


# ============================================================================
# PASO 6: ENTRENAMIENTO (Backpropagation + Gradient Descent)
# ============================================================================
"""
¿Cómo aprende la neurona?

  GRADIENT DESCENT (Descenso del Gradiente):
    Imagina que estás en una montaña con niebla. No puedes ver
    el valle (el punto con menor error), pero puedes sentir
    en qué dirección baja el terreno bajo tus pies.
    Caminas un paso en esa dirección. Repites hasta llegar al valle.

  BACKPROPAGATION:
    Es el algoritmo que calcula "¿cuánto contribuyó cada peso
    al error?" (los gradientes). Usa la regla de la cadena
    del cálculo diferencial.

    Para cada ejemplo:
      1. error = predicción - real
      2. gradiente = error × sigmoid'(z)
         donde sigmoid'(z) = pred × (1 - pred)
      3. Actualizar cada peso:
         w1 = w1 - learning_rate × gradiente × x1
         w2 = w2 - learning_rate × gradiente × x2
         b  = b  - learning_rate × gradiente

  LEARNING RATE (Tasa de aprendizaje):
    Controla el tamaño de cada paso.
    - Muy grande (ej: 10) → pasos enormes, se pasa de largo, no converge
    - Muy pequeño (ej: 0.0001) → pasos diminutos, tarda una eternidad
    - Justo (ej: 0.5) → pasos medianos, converge bien

  ÉPOCAS:
    Cada vez que la neurona ve TODOS los datos completos, es 1 época.
    Típicamente se necesitan cientos o miles de épocas para aprender.

¿Por qué usamos learning_rate = 0.5?
  Es un valor que funciona bien para este problema simple.
  En problemas reales se usa 0.001 - 0.01, pero con más datos
  y redes más complejas.

¿Por qué 1000 épocas?
  Es suficiente para que esta neurona simple converja.
  Ponemos un límite para que no corra para siempre.
"""

learning_rate = 0.5
epocas = 1000

print("\n\n🔄 PASO 6: ENTRENAMIENTO")
print(f"  Learning rate: {learning_rate}")
print(f"  Épocas: {epocas}")
print(f"  Datos de entrenamiento: {len(datos_entrenamiento)} ejemplos")
print(f"\n  Entrenando...")
print(f"\n  {'Época':<8} {'Loss':<12} {'w1':<10} {'w2':<10} {'bias':<10}")
print(f"  {'-'*50}")

for epoca in range(epocas):
    # --- Para cada ejemplo en los datos ---
    for horas, asistencia, real in datos_entrenamiento:

        # 1. Forward pass: hacer predicción
        pred, z_val = forward(horas, asistencia, w1, w2, b)

        # 2. Calcular el error
        error = pred - real

        # 3. Calcular el gradiente (derivada)
        #    La derivada de sigmoid es: sigmoid(z) × (1 - sigmoid(z))
        #    que es lo mismo que: pred × (1 - pred)
        gradiente = error * pred * (1 - pred)

        # 4. Actualizar los pesos (Gradient Descent)
        #    Restamos porque queremos IR EN CONTRA del gradiente
        #    (bajar la montaña, no subirla)
        w1 = w1 - learning_rate * gradiente * horas      # x1 = horas
        w2 = w2 - learning_rate * gradiente * asistencia  # x2 = asistencia
        b  = b  - learning_rate * gradiente               # bias no tiene entrada

    # Calcular loss después de cada época completa
    loss_actual = calcular_loss(datos_entrenamiento, w1, w2, b)

    # Mostrar progreso cada cierto número de épocas
    if epoca == 0 or (epoca + 1) % 100 == 0:
        print(f"  {epoca+1:<8} {loss_actual:<12.6f} {w1:<10.4f} {w2:<10.4f} {b:<10.4f}")


# ============================================================================
# PASO 7: RESULTADOS DEL ENTRENAMIENTO
# ============================================================================

loss_final = calcular_loss(datos_entrenamiento, w1, w2, b)

print("\n\n✅ PASO 7: RESULTADOS DEL ENTRENAMIENTO")
print(f"\n  Pesos finales aprendidos:")
print(f"    w1 (horas)      = {w1:.4f}")
print(f"    w2 (asistencia) = {w2:.4f}")
print(f"    b  (bias)       = {b:.4f}")
print(f"\n  Loss inicial:  {loss_inicial:.6f}")
print(f"  Loss final:    {loss_final:.6f}")
print(f"  Mejora:        {((loss_inicial - loss_final) / loss_inicial * 100):.1f}%")

print(f"""
  📝 ¿Qué significan estos pesos?
  
  w1 = {w1:.4f} (positivo y grande)
    → Las horas de estudio son MUY importantes para aprobar.
    
  w2 = {w2:.4f} (positivo)
    → La asistencia también ayuda a aprobar.
    
  b  = {b:.4f} (negativo)
    → Hay un umbral mínimo. No basta con estudiar un poquito,
      necesitas suficientes horas + asistencia para superar
      este valor negativo y que la neurona diga "aprueba".
""")


# ============================================================================
# PASO 8: VERIFICAR PREDICCIONES
# ============================================================================

print("🔍 PASO 8: VERIFICAR PREDICCIONES")
print(f"\n  {'#':<4} {'Horas':<7} {'Asist.':<8} {'Real':<10} {'Predicción':<12} {'Resultado':<12}")
print(f"  {'-'*55}")

correctas = 0
for i, (h, a, r) in enumerate(datos_entrenamiento):
    pred, _ = forward(h, a, w1, w2, b)
    es_correcto = (pred >= 0.5) == (r == 1)
    if es_correcto:
        correctas += 1
    real_txt = "Aprueba" if r == 1 else "Reprueba"
    pred_txt = f"{'Aprueba' if pred >= 0.5 else 'Reprueba'} ({pred:.2%})"
    check = "✅" if es_correcto else "❌"
    print(f"  {i+1:<4} {h:<7} {a:<8.2f} {real_txt:<10} {pred_txt:<20} {check}")

precision = correctas / len(datos_entrenamiento) * 100
print(f"\n  Precisión: {correctas}/{len(datos_entrenamiento)} = {precision:.0f}%")


# ============================================================================
# PASO 9: PROBAR CON ESTUDIANTES NUEVOS
# ============================================================================
"""
¿Por qué es importante probar con datos nuevos?

  El verdadero test de una IA no es si acierta en los datos
  con los que entrenó (eso sería como hacer un examen con
  las respuestas enfrente). Lo importante es si puede
  GENERALIZAR: predecir correctamente para datos que NUNCA ha visto.
"""

print("\n\n🆕 PASO 9: PROBAR CON TUS PROPIOS DATOS")
print("  Ingresa los datos de un estudiante y la neurona predecirá")
print("  si aprueba o no. Escribe 'salir' para terminar.\n")

while True:
    print("-" * 40)
    entrada = input("  Horas de estudio por semana (0-10): ").strip()
    if entrada.lower() == "salir":
        break
    try:
        horas = float(entrada)
        asistencia_pct = float(input("  Porcentaje de asistencia (0-100): ").strip())
        asistencia = asistencia_pct / 100  # Normalizar a 0-1
    except ValueError:
        print("  ⚠️  Por favor ingresa números válidos.\n")
        continue

    pred, z_val = forward(horas, asistencia, w1, w2, b)
    resultado = "✅ APRUEBA" if pred >= 0.5 else "❌ REPRUEBA"

    print(f"\n  📊 Resultado para: {horas} hrs/semana, {asistencia_pct}% asistencia")
    print(f"     Cálculo: z = ({horas} × {w1:.4f}) + ({asistencia:.2f} × {w2:.4f}) + ({b:.4f}) = {z_val:.4f}")
    print(f"     Probabilidad de aprobar: {pred:.2%}")
    print(f"     Predicción: {resultado}\n")


# ============================================================================
# PASO 10: RESUMEN FINAL
# ============================================================================

print(f"""

{'='*60}
  📚 RESUMEN: ¿QUÉ APRENDIMOS?
{'='*60}

  1. DATOS: Le dimos 10 ejemplos de estudiantes con sus
     horas de estudio, asistencia, y si aprobaron o no.

  2. NEURONA: Es una función matemática simple:
     z = (horas × w1) + (asistencia × w2) + bias
     salida = sigmoid(z)

  3. ENTRENAMIENTO: La neurona ajustó sus pesos w1, w2 y bias
     automáticamente usando gradient descent para minimizar
     el error en sus predicciones.

  4. RESULTADO: Después de {epocas} épocas, la neurona aprendió
     que estudiar más horas (w1={w1:.2f}) y asistir más
     (w2={w2:.2f}) aumenta la probabilidad de aprobar.

  5. GENERALIZACIÓN: La neurona puede predecir para estudiantes
     nuevos que nunca vio durante el entrenamiento.

  💡 ESTO ES LA BASE DE TODA LA IA MODERNA.
     ChatGPT, reconocimiento facial, autos autónomos...
     todo usa el mismo principio, pero con MILLONES de
     neuronas conectadas entre sí (redes neuronales profundas).
{'='*60}
""")