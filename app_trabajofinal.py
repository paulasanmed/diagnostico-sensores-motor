import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.title("Dashboard: Análisis de Sensores del Motor")

# Carga y limpieza de columnas
df = pd.read_csv('engine_data.csv')
df.columns = df.columns.str.strip().str.lower()

sensores = ['engine rpm', 'lub oil pressure', 'fuel pressure',
            'coolant pressure', 'lub oil temp', 'coolant temp']

# 0. Recuento y porcentajes arriba del todo
total = len(df)
ok = len(df[df['engine condition'] == 0])
err = len(df[df['engine condition'] == 1])

c1, c2, c3 = st.columns(3)
c1.metric("Total registros", f"{total:,}")
c2.metric("Correcto (0)", f"{ok:,} ({ok/total*100:.1f}%)")
c3.metric("Error (1)", f"{err:,} ({err/total*100:.1f}%)")

st.divider()

# 1. Comparativa interactiva por sensor
st.subheader("1. Análisis individual por sensor")
sensor_elegido = st.selectbox("Elige un sensor:", sensores)

tipo_grafico = st.radio(
    "¿Qué comparativa quieres ver?",
    ["Distribución", "Comparativa de medias", "Boxplot"],
    horizontal=True
)

fig1, ax1 = plt.subplots(figsize=(8, 4))
datos_0 = df[df['engine condition'] == 0][sensor_elegido]
datos_1 = df[df['engine condition'] == 1][sensor_elegido]

if tipo_grafico == "Distribución":
    ax1.hist(datos_0, bins=25, alpha=0.6, color='#2C8341', edgecolor='black', label='Correcto (0)')
    ax1.hist(datos_1, bins=25, alpha=0.6, color='#521010', edgecolor='black', label='Error (1)')
    ax1.set_title(f'Distribución de {sensor_elegido} por estado')
    ax1.set_xlabel(sensor_elegido.capitalize())
    ax1.set_ylabel('Número de registros')
    ax1.legend()
elif tipo_grafico == "Comparativa de medias":
    ax1.bar(['Correcto (0)', 'Error (1)'], [datos_0.mean(), datos_1.mean()], color=['#2C8341', '#521010'], width=0.5)
    ax1.set_title(f'Media de {sensor_elegido} según estado')
    ax1.set_ylabel(f'Media de {sensor_elegido}')
else:
    bp = ax1.boxplot([datos_0, datos_1], tick_labels=['Correcto (0)', 'Error (1)'], patch_artist=True)
    bp['boxes'][0].set_facecolor('#2C8341')
    bp['boxes'][1].set_facecolor('#521010')
    ax1.set_title(f'Boxplot de {sensor_elegido} por estado')
    ax1.set_ylabel(sensor_elegido.capitalize())

ax1.grid(True, linestyle='--', alpha=0.3)
st.pyplot(fig1)

st.divider()

# 2. Botones para sacar las gráficas globales o el resumen
st.subheader("2. Gráficas globales y estadísticas")

if "vista" not in st.session_state:
    st.session_state.vista = "scatter"

b1, b2, b3 = st.columns(3)
if b1.button("Diagramas de dispersión (Scatter)"):
    st.session_state.vista = "scatter"
if b2.button("Matriz de correlación"):
    st.session_state.vista = "correlacion"
if b3.button("Tabla resumen"):
    st.session_state.vista = "resumen"

if st.session_state.vista == "scatter":
    estado_0 = df[df['engine condition'] == 0]
    estado_1 = df[df['engine condition'] == 1]

    fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4.5))
    ax2[0].scatter(estado_1['engine rpm'], estado_1['fuel pressure'], color='#521010', s=3, alpha=0.25, edgecolors='none', label='Error (1)')
    ax2[0].scatter(estado_0['engine rpm'], estado_0['fuel pressure'], color='#2C8341', s=3, alpha=0.30, edgecolors='none', label='Correcto (0)')
    ax2[0].set_title('RPM frente a Presión del combustible')
    ax2[0].set_xlabel('Revoluciones por minuto (rpm)')
    ax2[0].set_ylabel('Presión del combustible')
    ax2[0].grid(True, linestyle='--', alpha=0.4)
    ax2[0].legend(markerscale=4)

    ax2[1].scatter(estado_1['lub oil temp'], estado_1['coolant temp'], color='#521010', s=3, alpha=0.25, edgecolors='none', label='Error (1)')
    ax2[1].scatter(estado_0['lub oil temp'], estado_0['coolant temp'], color='#2C8341', s=3, alpha=0.30, edgecolors='none', label='Correcto (0)')
    ax2[1].set_title('Temp. lubricante frente a refrigerante')
    ax2[1].set_xlabel('Temperatura del lubricante (°C)')
    ax2[1].set_ylabel('Temperatura del refrigerante (°C)')
    ax2[1].grid(True, linestyle='--', alpha=0.4)
    ax2[1].legend(markerscale=4)

    plt.tight_layout()
    st.pyplot(fig2)

elif st.session_state.vista == "correlacion":
    corr = df.corr()
    fig3, ax3 = plt.subplots(figsize=(7, 5))
    im = ax3.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    fig3.colorbar(im, ax=ax3)
    ax3.set_xticks(np.arange(len(corr.columns)))
    ax3.set_yticks(np.arange(len(corr.columns)))
    ax3.set_xticklabels(corr.columns, rotation=45, ha='right')
    ax3.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax3.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color="black", fontsize=8)
    ax3.set_title("Matriz de correlación entre variables")
    plt.tight_layout()
    st.pyplot(fig3)

else:
    st.dataframe(df.describe().round(2))

st.divider()

# 3. Explorador de registros
st.subheader("3. Explorador de registros por estado")
opcion = st.radio("Filtrar tabla:", ["Todos", "Correcto (0)", "Error (1)"], horizontal=True)

if opcion == "Correcto (0)":
    df_filtrado = df[df['engine condition'] == 0].reset_index(drop=True)
elif opcion == "Error (1)":
    df_filtrado = df[df['engine condition'] == 1].reset_index(drop=True)
else:
    df_filtrado = df.reset_index(drop=True)

st.write(f"Registros encontrados: **{len(df_filtrado):,}**")
st.dataframe(df_filtrado.head(100), width='stretch')
