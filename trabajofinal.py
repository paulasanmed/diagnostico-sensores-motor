import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------------------------------------
# PREPARAR LA BASE DE DATOS
# ----------------------------------------------------------

# 1. Defino el dataframe

df = pd.read_csv('engine_data.csv')
print(df.info()) 
# vemos que todos los datos los lee como numéricos (int64 y float64 según corresponda), por lo que no hay que ajustar tipos de datos.
df_copia = df.copy() # creo una copia para poder trabajar sobre ella en vez de sobre el original.

# 2. Búsqueda de errores y limpieza de datos

# Duplicados
print(f'Hay {df_copia.duplicated().sum()} valores duplicados.') # pone que hay 0 duplicados, así que no hay que quitar nada.

# Nulos
print(f'Hay {df_copia.isnull().sum().sum()} valores nulos.') # también pone que hay 0 nulos.

# Unificar mayúsculas / minúsculas
# Como son todos datos numéricos, no hay más que unificar las categorías por estética
df_copia.columns = df_copia.columns.str.strip().str.lower()
# print(df_copia.columns) # para ver que se han unificado bien, luego comento esta línea

# 3. Búsqueda de datos extraños

# Como son mediciones físicas, compruebo si hay valores negativos en todo el dataframe
print(f'Hay {(df_copia < 0).sum().sum()} valores negativos.')

# Reviso cada columna del dataframe con cuantiles para ver si hay datos atípicos.
atipicos_por_columna = {} # diccionario para guardar los atípicos de cada columna

for col in df_copia.columns:
    Q1 = df_copia[col].quantile(0.25)
    Q3 = df_copia[col].quantile(0.75)
    IQR = Q3 - Q1
    limite_inferior = Q1 - 1.5 * IQR
    limite_superior = Q3 + 1.5 * IQR
    
    atipicos = df_copia[
        (df_copia[col] < limite_inferior) |
        (df_copia[col] > limite_superior)
    ]
    atipicos_por_columna[col] = atipicos # guardo los atípicos de esa columna por si luego los necesito
    
    print(f'{col}: límites [{limite_inferior:.2f}, {limite_superior:.2f}]: {len(atipicos)} datos atípicos')
# No imputo con la mediana porque al ser un dataset de anomalías
# los valores extremos contienen la información del comportamiento crítico del motor.

# También compruebo que la columna de estado sólo tome valores 0 o 1.

print(df_copia['engine condition'].value_counts()) # cuento cuantos datos con cada valor hay

estados_invalidos = df_copia[  
    (df_copia['engine condition'] != 0) &
    (df_copia['engine condition'] != 1) # guardo los datos inválidos por si lo hubiese, para quitarlos.
]
print(f'Hay {len(estados_invalidos)} filas con valores distintos de 0 y 1.') # pone que hay 0, asi que no hay que hacer nada.


# ----------------------------------------------------------
# ANÁLISIS DE LOS DATOS
# ----------------------------------------------------------

print(df_copia.describe())

# Estadísticas por estado del motor

# Comparo media, mediana y desviación típica separando estado 0 y estado 1
sensores = ['engine rpm', 'lub oil pressure', 'fuel pressure',
            'coolant pressure', 'lub oil temp', 'coolant temp']
resumen_estado = df_copia.groupby('engine condition')[sensores].agg(['mean', 'median', 'std']).round(2)
print(resumen_estado)

# Hago la matriz de correlación entre todas las variables
corr = df_copia.corr().round(2)
print(corr)


# ----------------------------------------------------------
# VISUALIZACIÓN
# ----------------------------------------------------------

# Fijo la paleta de colores
colores = ["#521010", "#2C8341"]

# Separo los datos según el estado para usarlos en las gráficas comparativas
estado_0 = df_copia[df_copia['engine condition'] == 0]
estado_1 = df_copia[df_copia['engine condition'] == 1]

# Muestro la proporción de cada estado en una pie chart
categorias = ["Error", "Correcto"]
valores = [len(estado_1), len(estado_0)]
fig = plt.figure(figsize=(7, 5))
plt.pie(valores, labels=categorias, autopct='%1.1f%%', colors=colores) # autopct muestra el porcentaje de cada categoría
plt.title("Distribución de estados del motor")
plt.savefig('proporcion_estados.png', dpi=150)
plt.show()

# Histogramas de la distribución de cada sensor
# Los genero en una sola ventana, con dos filas y tres columnas
fig, ax = plt.subplots(2, 3, figsize=(12, 8))

for i, col in enumerate(sensores):
    fila = i // 3      # 0 para los 3 primeros, 1 para los 3 últimos
    columna = i % 3    # 0, 1, 2 en cada fila
    
    media = df_copia[col].mean()
    
    ax[fila, columna].hist(df_copia[col], bins=25, color='#2C8341', edgecolor='black', alpha=0.8)
    ax[fila, columna].axvline(media, color='#521010', linestyle='--', linewidth=1.8, label=f'Media: {media:.2f}')
    ax[fila, columna].set_title(col.capitalize())
    ax[fila, columna].set_xlabel('Valor medido')
    ax[fila, columna].set_ylabel('Frecuencia')
    ax[fila, columna].grid(axis='y', linestyle='--', alpha=0.4)
    ax[fila, columna].legend()

fig.suptitle('Distribución de los sensores', fontsize=14)
plt.tight_layout()
plt.savefig('histogramas_sensores.png', dpi=150)
plt.show()

# Histogramas comparativos de cada sensor según el estado del motor
fig, ax = plt.subplots(2, 3, figsize=(12, 8))

for i, col in enumerate(sensores):
    fila = i // 3
    columna = i % 3
    
    ax[fila, columna].hist(estado_0[col], bins=25, color='#2C8341', edgecolor='black', alpha=0.6, label='Correcto (0)')
    ax[fila, columna].hist(estado_1[col], bins=25, color='#521010', edgecolor='black', alpha=0.6, label='Error (1)')
    ax[fila, columna].set_title(col.capitalize())
    ax[fila, columna].set_xlabel('Valor medido')
    ax[fila, columna].set_ylabel('Frecuencia')
    ax[fila, columna].grid(axis='y', linestyle='--', alpha=0.4)
    ax[fila, columna].legend()

fig.suptitle('Distribución de los sensores por estado del motor', fontsize=14)
plt.tight_layout()
plt.savefig('histogramas_comparativos.png', dpi=150)
plt.show()

# Boxplot para cada sensor también según el estado del motor
fig, ax = plt.subplots(2, 3, figsize=(12, 8))

for i, col in enumerate(sensores):
    fila = i // 3
    columna = i % 3

    df_copia.boxplot(column=col, by='engine condition', ax=ax[fila, columna])
    ax[fila, columna].set_title(col.capitalize())
    ax[fila, columna].set_xlabel('Estado del motor')
    ax[fila, columna].set_ylabel('Valor medido')

fig.suptitle('Comparación de los sensores por estado del motor', fontsize=14)
plt.tight_layout()
plt.savefig('boxplots_sensores.png', dpi=150)
plt.show()

# Hago también el mapa de correlación
plt.figure(figsize=(7, 6))
plt.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(label='Correlación')
labels = ['Revoluciones por minuto', 'Presión del lubricante', 'Presión del combustible', 'Presión del refrigerante', 'Temperatura del lubricante', 'Temperatura del refrigerante', 'Estado del motor']
plt.xticks(range(7), labels, rotation=25, ha='right', size=7.5)
plt.yticks(range(7), labels)
for i in range(7):
    for j in range(7):
        plt.text(j, i, f'{corr.iloc[i,j]:.2f}', ha='center', va='center')
plt.tight_layout()
plt.savefig('matriz_correlacion.png', dpi=150)
plt.show()

# Scatter para ver la relación entre sensores según el estado del motor
fig, ax = plt.subplots(1, 2, figsize=(13, 5))

# Gráfico 1: Revoluciones por minuto frente a Presión del combustible
ax[0].scatter(estado_1['engine rpm'], estado_1['fuel pressure'],
              color='#521010', s=3, alpha=0.25, edgecolors='none', label='Error (1)')
ax[0].scatter(estado_0['engine rpm'], estado_0['fuel pressure'],
              color='#2C8341', s=3, alpha=0.30, edgecolors='none', label='Correcto (0)')
ax[0].set_title('RPM frente a Presión del combustible')
ax[0].set_xlabel('Revoluciones por minuto (rpm)')
ax[0].set_ylabel('Presión del combustible')
ax[0].grid(True, linestyle='--', alpha=0.4)
ax[0].legend(markerscale=4)

# Gráfico 2: Temperatura del lubricante frente a Temperatura del refrigerante
ax[1].scatter(estado_1['lub oil temp'], estado_1['coolant temp'],
              color='#521010', s=3, alpha=0.25, edgecolors='none', label='Error (1)')
ax[1].scatter(estado_0['lub oil temp'], estado_0['coolant temp'],
              color='#2C8341', s=3, alpha=0.30, edgecolors='none', label='Correcto (0)')
ax[1].set_title('Temperatura lubricante frente a refrigerante')
ax[1].set_xlabel('Temperatura del lubricante (°C)')
ax[1].set_ylabel('Temperatura del refrigerante (°C)')
ax[1].grid(True, linestyle='--', alpha=0.4)
ax[1].legend(markerscale=4)

fig.suptitle('Diagramas de dispersión entre sensores según el estado del motor', fontsize=13)
plt.tight_layout()
plt.savefig('scatter_sensores.png', dpi=150)
plt.show()