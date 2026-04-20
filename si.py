########################################################
#Numpy
#

import numpy as np


print("=" * 60)
print("sección de numpy")
print("=" * 60)


array_1d = np.array([10,20,30,40,50])
print("lista de numeros", array_1d)
print("tipo de datos de la lista", array_1d.dtype)
print("Forma:", array_1d.size)
print("Tamaño:", array_1d.size)




############################################################3333
#matriz


matriz = np.array([
    [1,2,3,4],
    [5,6,7,8],
    [9,10,11,12]    
])

print("matriz: \n", matriz)
print("forma", matriz.shape)
print("dimensiones", matriz.ndim)
print("tamaño", matriz.size)



#3Dprint
array_3d = np.zeros((2,3,4))

print("impresion de array en 3d", array_3d)
print("impresion de array en 3d", array_3d.shape)
###########################
# Funciones para crear arrays

arr_rango = np.arange(0,10,2)
print("array con rango", arr_rango)

arr_lineal=np.linspace(0,1,5)
print("array con linspace", arr_lineal)

arr_unos = np.ones((2,3))
print("matriz de unos", arr_unos)

identidad = np.eye(3)
print("matriz de identidad", identidad)

np.random.seed(42)

arr_aleatorio = np.random.randint(1,100, size=(3,3))
print("array aleatorio", arr_aleatorio)
#######################
# Indices

datos = np.array([100,200,300,400,500,600])

print("array completo", datos)

print("array posición 0", datos[0])
print("array posición 2", datos[2])
print("array posición -1", datos[-1])
print("array posición -5", datos[-5])
print("array indice 1-4", datos[1:4])
print("array indice apartir del 2", datos[::2])




#################################
# Operaciones en numpy

a = np.array([1,2,3,4,5])
b = np.array([10,20,30,40,50])

print("a = ",a)
print("b = ",b)
print("a + b", a+b)
print("a - b", a-b)
print("a * b", a*b)
print("a / b", a/b)
print("a**", a**2)
print("a*", a*10)
