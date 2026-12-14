
# Análisis de Telemetría y Diagnóstico Visual de Fallos en Motores

Auditoría estadística, análisis exploratorio de datos (EDA) y cuadro de mando interactivo en Python y Streamlit para la detección de anomalías en motores a partir de señales físicas de sensores. Este proyecto constituye la fase previa de exploración y diagnóstico visual antes del entrenamiento de modelos predictivos de *Machine Learning*.

## Conjunto de Datos
Se analizan **19.535 registros** (`engine_data.csv`) correspondientes a seis magnitudes físicas continuas y una variable objetivo binaria (`engine condition`: `0` Correcto — 36.9%, `1` Error — 63.1%):
* `engine rpm`: Velocidad de giro del motor (rpm).
* `lub oil pressure` / `lub oil temp`: Presión y temperatura ($^\circ\text{C}$) del aceite lubricante.
* `fuel pressure`: Presión del circuito de combustible.
* `coolant pressure` / `coolant temp`: Presión y temperatura ($^\circ\text{C}$) del líquido refrigerante.

## Decisiones Técnicas y Hallazgos
* **Conservación de valores atípicos (IQR):** Tras verificar la ausencia de nulos, duplicados o valores físicos negativos, se optó por no imputar ni eliminar los *outliers* detectados mediante rango intercuartílico, ya que los picos térmicos y caídas bruscas de régimen contienen la información crítica de los fallos.
* **Comportamiento por estado operativo:** En estado de fallo (`1`), la velocidad media del motor cae un **16.7%** (de $884.23$ a $736.75\text{ rpm}$) y la presión media del combustible aumenta un **10.6%**, registrándose además picos aislados de temperatura del refrigerante por encima de $190\,^\circ\text{C}$.
* **Justificación de modelos no lineales:** Las bajas correlaciones lineales individuales con el estado del motor ($r = -0.27$ en RPM como máximo) y el solapamiento en el espacio de fases evidencian la necesidad de emplear algoritmos no lineales multivariantes en la fase de modelado predictivo.

## Aplicación Interactiva (Streamlit)
El dashboard (`app_trabajofinal.py`) permite:
1. Visualizar métricas globales y distribución de estados operativos.
2. Inspeccionar cada sensor de forma individual (histogramas comparativos, medias por estado y diagramas de caja).
3. Explorar relaciones multivariantes (diagramas de dispersión y matriz de correlación) y filtrar registros en tiempo real.

## Instalación y Uso
```bash
pip install -r requirements.txt
streamlit run app_trabajofinal.py
