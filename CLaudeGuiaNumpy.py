########################################################
# GUÍA DE NUMPY - Referencia con ejemplos comentados
# NumPy es la biblioteca base de Python para cómputo numérico.
# Permite crear y manipular arreglos multidimensionales de forma
# eficiente, además de ofrecer funciones matemáticas optimizadas.
########################################################

import numpy as np


print("=" * 60)
print("SECCIÓN DE NUMPY")
print("=" * 60)


# ============================================================
# 1. ARREGLOS 1D (vectores)
# ============================================================
# np.array() convierte una lista de Python en un arreglo NumPy.
# A diferencia de una lista, todos los elementos deben ser
# del mismo tipo de dato (int, float, etc.).

array_1d = np.array([10, 20, 30, 40, 50])

print("Lista de números:", array_1d)

# .dtype → tipo de dato almacenado (int32, float64, etc.)
print("Tipo de datos del arreglo:", array_1d.dtype)

# .size → número total de elementos en el arreglo
print("Forma:", array_1d.size)   # OJO: esto debería ser .shape para la forma
print("Tamaño:", array_1d.size)


# ============================================================
# 2. ARREGLOS 2D (matrices)
# ============================================================
# Una matriz se crea pasando una lista de listas.
# Cada lista interior representa una fila.
# Todas las filas deben tener el mismo número de columnas.

matriz = np.array([
    [1,  2,  3,  4],
    [5,  6,  7,  8],
    [9, 10, 11, 12]
])

print("\nMatriz:\n", matriz)

# .shape → tupla (filas, columnas) — describe la estructura del arreglo
print("Forma (filas, columnas):", matriz.shape)   # (3, 4)

# .ndim → número de dimensiones: 1D, 2D, 3D...
print("Dimensiones:", matriz.ndim)                # 2

# .size → total de elementos = filas × columnas
print("Tamaño total de elementos:", matriz.size)  # 12


# ============================================================
# 3. ARREGLOS 3D
# ============================================================
# Un arreglo 3D se puede pensar como un "cubo":
# (capas, filas, columnas) — útil en imágenes, video, etc.
# np.zeros() crea un arreglo relleno completamente con ceros.

array_3d = np.zeros((2, 3, 4))  # 2 capas, 3 filas, 4 columnas

print("\nArreglo 3D de ceros:\n", array_3d)
print("Forma del arreglo 3D:", array_3d.shape)  # (2, 3, 4)


# ============================================================
# 4. FUNCIONES PARA CREAR ARREGLOS
# ============================================================

# np.arange(inicio, fin, paso)
# Similar al range() de Python, pero genera un arreglo NumPy.
# El valor final NO está incluido.
arr_rango = np.arange(0, 10, 2)
print("\nArreglo con arange (0 a 10, paso 2):", arr_rango)
# → [0 2 4 6 8]

# np.linspace(inicio, fin, cantidad)
# Genera N valores igualmente espaciados entre inicio y fin.
# A diferencia de arange, el valor final SÍ está incluido.
arr_lineal = np.linspace(0, 1, 5)
print("Arreglo con linspace (0 a 1, 5 puntos):", arr_lineal)
# → [0.   0.25 0.5  0.75 1.  ]

# np.ones((filas, columnas))
# Crea una matriz rellena de unos. Útil para inicializar pesos.
arr_unos = np.ones((2, 3))
print("Matriz de unos (2x3):\n", arr_unos)

# np.eye(n)
# Crea una matriz identidad de n×n:
# unos en la diagonal principal, ceros en el resto.
identidad = np.eye(3)
print("Matriz identidad (3x3):\n", identidad)

# np.random.seed(n) — fija la semilla del generador aleatorio.
# Esto hace que los números "aleatorios" sean reproducibles:
# siempre obtendrás los mismos resultados con la misma semilla.
np.random.seed(42)

# np.random.randint(min, max, size=(filas, columnas))
# Genera enteros aleatorios en el rango [min, max).
arr_aleatorio = np.random.randint(1, 100, size=(3, 3))
print("Arreglo aleatorio (3x3):\n", arr_aleatorio)


# ============================================================
# 5. INDEXACIÓN Y SLICING (acceso a elementos)
# ============================================================
# Los índices en Python/NumPy empiezan en 0.
# También se admiten índices negativos: -1 es el último elemento.

datos = np.array([100, 200, 300, 400, 500, 600])

print("\nArreglo completo:", datos)

# Acceso por posición positiva (de izquierda a derecha)
print("Posición 0 (primer elemento):", datos[0])   # 100
print("Posición 2:", datos[2])                      # 300

# Acceso por posición negativa (de derecha a izquierda)
print("Posición -1 (último):", datos[-1])           # 600
print("Posición -5 (quinto desde el final):", datos[-5])  # 200

# Slicing: datos[inicio:fin] — el índice fin NO se incluye
print("Índices 1 al 3 (datos[1:4]):", datos[1:4])  # [200 300 400]

# Paso: datos[inicio:fin:paso] — con paso 2 toma uno sí, uno no
print("Cada 2 elementos (datos[::2]):", datos[::2]) # [100 300 500]


# ============================================================
# 6. OPERACIONES ARITMÉTICAS (Broadcasting)
# ============================================================
# NumPy aplica operaciones elemento a elemento entre arreglos
# del mismo tamaño. Esto se llama "vectorización" y es mucho
# más eficiente que usar un bucle for.
# También puede operar un arreglo con un escalar (Broadcasting).

a = np.array([1, 2, 3, 4, 5])
b = np.array([10, 20, 30, 40, 50])

print("\na =", a)
print("b =", b)

# Operaciones elemento a elemento
print("a + b =", a + b)    # [11 22 33 44 55]
print("a - b =", a - b)    # [-9 -18 -27 -36 -45]
print("a * b =", a * b)    # [10 40 90 160 250]
print("a / b =", a / b)    # [0.1 0.1 0.1 0.1 0.1]

# Broadcasting: operación entre arreglo y escalar
print("a ** 2 =", a ** 2)  # [1 4 9 16 25]  (cada elemento al cuadrado)
print("a * 10 =", a * 10)  # [10 20 30 40 50] (cada elemento × 10)
