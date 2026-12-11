
import streamlit as st
import pandas as pd
from groq import Groq
import os
import joblib

# Configuración
st.set_page_config(
    page_title="Asistente Académico IA",
    page_icon="🎓",
    layout="wide"
)

# Diseño visual
st.markdown("""
<style>
.stApp {background-color: #F5F7FB;}
h1, h2, h3 {color: #183153;}
div[data-testid="stSidebar"] {background-color: #E9EFF8;}
</style>
""", unsafe_allow_html=True)

# Logo institucional
st.image("Logo_Steam.png", width=320)

# Cargar datos
df = pd.read_csv("DataSet_Universidad_IA.csv")

# Cargar modelo SVM entrenado
artefacto = joblib.load("modelo_svm.pkl")
modelo_svm = artefacto["modelo"]
columnas_modelo = artefacto["columnas"]

resultados_svm = """
RESULTADOS DE LOS MODELOS DE CLASIFICACIÓN

Se evaluaron tres modelos: SVM, Regresión Logística
y Random Forest.

COMPARACIÓN DE MODELOS:

SVM:
Accuracy: 0.4187
Balanced Accuracy: 0.3783
Precision Macro: 0.4285
Recall Macro: 0.3783
F1-Score Macro: 0.3484

Regresión Logística:
Accuracy: 0.4092
Balanced Accuracy: 0.3276
Precision Macro: 0.3345
Recall Macro: 0.3276
F1-Score Macro: 0.3111

Random Forest:
Accuracy: 0.5010
Balanced Accuracy: 0.2733
Precision Macro: 0.2239
Recall Macro: 0.2733
F1-Score Macro: 0.2363

MODELO SVM OPTIMIZADO:

Se seleccionó SVM por presentar los mejores resultados
en Balanced Accuracy, Precision Macro, Recall Macro
y F1-Score Macro entre los tres modelos evaluados.

Reporte de clasificación:

Clase 0:
Precision: 0.10
Recall: 0.14
F1-score: 0.12
Support: 21

Clase 1:
Precision: 0.16
Recall: 0.36
F1-score: 0.22
Support: 42

Clase 2:
Precision: 0.21
Recall: 0.58
F1-score: 0.31
Support: 78

Clase 3:
Precision: 0.96
Recall: 0.42
F1-score: 0.58
Support: 207

Clase 4:
Precision: 0.71
Recall: 0.39
F1-score: 0.51
Support: 175

Total de observaciones evaluadas: 523.

MATRIZ DE CONFUSIÓN DEL SVM:

[[3, 3, 12, 0, 3],
 [4, 15, 16, 1, 6],
 [7, 14, 45, 2, 10],
 [8, 30, 73, 87, 9],
 [7, 32, 66, 1, 69]]

Las filas representan los valores reales y las columnas
representan las predicciones del modelo.

INTERPRETACIÓN:

SVM presenta el mejor equilibrio comparativo entre
las métricas evaluadas, aunque su desempeño predictivo
todavía presenta limitaciones.

El modelo muestra dificultades para clasificar
correctamente todas las clases, especialmente las
clases minoritarias.

No deben establecerse relaciones causales a partir
de estas métricas de clasificación.

VARIABLE OBJETIVO DEL MODELO:

La variable objetivo es:
AI Usage [I use generative AI tools regularly for academic purposes.]

El modelo SVM realiza una clasificación de cinco clases
codificadas numéricamente como 0, 1, 2, 3 y 4.

Estas clases representan los niveles de respuesta de la
variable objetivo sobre el uso regular de herramientas
de inteligencia artificial generativa con fines académicos.

Al interpretar las predicciones, se debe tener presente
que los valores son categorías codificadas y no porcentajes.


DISTRIBUCIÓN DE LA VARIABLE OBJETIVO:

Variable:
AI Usage [I use generative AI tools regularly for academic purposes.]

Total de registros: 2613

Distribución por clase:
Clase 0: 103 registros (3.94%)
Clase 1: 211 registros (8.07%)
Clase 2: 391 registros (14.96%)
Clase 3: 1034 registros (39.57%)
Clase 4: 874 registros (33.45%)

Las clases 3 y 4 representan aproximadamente el 73.02%
de las observaciones.

La distribución muestra un desbalance entre las clases.
No se debe asignar una etiqueta verbal a cada clase
sin verificar previamente el diccionario de codificación.


DICCIONARIO DE CODIFICACIÓN:

Variables predictoras:
Se utilizaron 24 variables Likert codificadas así:
1 = Strongly Disagree
2 = Disagree
3 = Neutral
4 = Agree
5 = Strongly Agree

Variable objetivo:
AI Usage [I use generative AI tools regularly for academic purposes.]

La variable objetivo se codificó así:
0 = Strongly Disagree
1 = Disagree
2 = Neutral
3 = Agree
4 = Strongly Agree

IMPORTANTE:
La codificación de las variables predictoras es diferente
de la codificación de la variable objetivo.

Al interpretar resultados, se debe respetar esta diferencia.
Los valores numéricos representan categorías ordinales,
no porcentajes ni cantidades absolutas.


PREPARACIÓN DE LOS DATOS:

Se utilizaron 24 variables Likert predictoras
y una variable objetivo.

La división de los datos se realizó mediante
train_test_split de Scikit-learn.

Parámetros utilizados:
- test_size = 0.20
- random_state = 42
- stratify = y

Esto corresponde a una división aproximada de:
- 80% para entrenamiento: 2090 registros.
- 20% para prueba: 523 registros.

Se utilizó estratificación para conservar
la distribución proporcional de las clases
de la variable objetivo en ambos conjuntos.

La semilla aleatoria 42 permite reproducir
la división de los datos.


COMPARACIÓN FINAL DE MODELOS

SVM:
Accuracy: 0.4187
Balanced Accuracy: 0.3783
Precision Macro: 0.4285
Recall Macro: 0.3783
F1-Score Macro: 0.3484

SVM optimizado:
Accuracy: 0.4187
Balanced Accuracy: 0.3783
Precision Macro: 0.4285
Recall Macro: 0.3783
F1-Score Macro: 0.3484

Regresión Logística:
Accuracy: 0.4092
Balanced Accuracy: 0.3276
Precision Macro: 0.3345
Recall Macro: 0.3276
F1-Score Macro: 0.3111

Random Forest:
Accuracy: 0.5010
Balanced Accuracy: 0.2733
Precision Macro: 0.2239
Recall Macro: 0.2733
F1-Score Macro: 0.2363

MODELO SELECCIONADO:
SVM, con F1-Score Macro de 0.3484.

"""


# Definimos la clase ChatGroq
class ChatGroq:
    def __init__(self, system_instruction="Eres un asistente amigable e inteligente."):
        self.client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
        self.historial = [
            {"role": "system", "content": system_instruction}
        ]

    def enviar_mensaje(self, mensaje_usuario):
        self.historial.append({"role": "user", "content": mensaje_usuario})

        completion = self.client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=self.historial,
            temperature=0.7,
            max_tokens=1024,
            top_p=1,
            stream=False
        )

        respuesta = completion.choices[0].message.content
        self.historial.append({"role": "assistant", "content": respuesta})
        return respuesta


# Definimos la identidad de nuestro asistente académico

instruccion_datos = f"""
INFORMACIÓN DE LA INVESTIGACIÓN:

{resultados_svm}
"""

instruccion = """
Eres un asistente académico especializado en una investigación
sobre el uso de herramientas de inteligencia artificial generativa
con fines académicos en estudiantes universitarios.

Tu función es ayudar a comprender, analizar e interpretar
los resultados de esta investigación.

Debes cumplir las siguientes reglas:

1. Responde con lenguaje académico, claro y preciso.
2. Explica los resultados estadísticos de manera comprensible.
3. Ayuda a interpretar tablas, gráficas y métricas.
4. Explica los resultados del modelo de clasificación SVM.
5. Diferencia los resultados observados de las interpretaciones
   y conclusiones.
6. No inventes cifras, resultados, variables ni conclusiones.
7. Si no tienes información suficiente para responder,
   indícalo claramente.
8. No presentes suposiciones como resultados comprobados.
9. Explica los conceptos técnicos con ejemplos sencillos.
10. Mantén un enfoque académico y objetivo.

Basa tus respuestas en la información de la investigación
que se te proporcione.
"""
instruccion += f"""

INFORMACIÓN DE LA INVESTIGACIÓN:
{resultados_svm}
"""

# Menú lateral
st.sidebar.title("🎓 Asistente IA")
st.sidebar.write("Investigación académica")

seccion = st.sidebar.radio(
    "Navegación",
    ["Inicio", "Análisis de datos", "Predicción SVM", "Asistente académico"]
)

# Inicio
if seccion == "Inicio":
    st.title("Asistente Académico de Inteligencia Artificial")
    st.subheader("Uso de herramientas de IA generativa en estudiantes universitarios")

    st.write(
        "Explora los datos de la investigación, consulta el modelo "
        "predictivo SVM y conversa con nuestro asistente inteligente."
    )

    col1, col2, col3 = st.columns(3)

    col1.info("📊 **Análisis de datos**\n\nExplora los resultados.")
    col2.info("🧠 **Modelo SVM**\n\nRealiza predicciones.")
    col3.info("💬 **Asistente IA**\n\nResuelve tus dudas.")

# Análisis exploratorio
elif seccion == "Análisis de datos":
    st.title("📊 Análisis exploratorio de datos")

    col1, col2, col3 = st.columns(3)

    col1.metric("Registros", f"{df.shape[0]:,}")
    col2.metric("Variables", df.shape[1])
    col3.metric("Datos faltantes", int(df.isnull().sum().sum()))

    st.subheader("Distribución del uso regular de IA")

    variable = "AI Usage [I use generative AI tools regularly for academic purposes.]"

    distribucion = df[variable].value_counts().reindex(
        ["Strongly Disagree", "Disagree", "Neutral", "Agree", "Strongly Agree"]
    ).fillna(0)

    st.bar_chart(distribucion)

    st.subheader("Distribución por género")
    st.bar_chart(df["Gender"].value_counts())

    st.subheader("Tipo de universidad")
    st.bar_chart(df["University Type"].value_counts())

    st.subheader("Vista de los datos")
    st.dataframe(df.head(10), use_container_width=True)

# Predicción
elif seccion == "Predicción SVM":
    st.title("🧠 Modelo de clasificación SVM")
    st.write(
        "Completa las siguientes preguntas para estimar "
        "el nivel de uso regular de herramientas de IA."
    )

    st.caption(
        "Escala: 1 = Strongly Disagree | 2 = Disagree | "
        "3 = Neutral | 4 = Agree | 5 = Strongly Agree"
    )

    with st.form("formulario_svm"):
        respuestas = {}

        for columna in columnas_modelo:
            respuestas[columna] = st.select_slider(
                columna,
                options=[1, 2, 3, 4, 5],
                value=3
            )

        enviar = st.form_submit_button("Realizar predicción")

    if enviar:
        datos = pd.DataFrame(
            [respuestas],
            columns=columnas_modelo
        )

        prediccion = modelo_svm.predict(datos)[0]

        categorias = {
            0: "Strongly Disagree",
            1: "Disagree",
            2: "Neutral",
            3: "Agree",
            4: "Strongly Agree"
        }

        st.subheader("Resultado de la predicción")
        st.success(f"Categoría estimada: **{categorias[int(prediccion)]}**")

# Asistente
elif seccion == "Asistente académico":
    from groq import Groq

    st.title("💬 Asistente académico")
    st.caption("Consulta los resultados de la investigación sobre IA generativa.")

    @st.cache_resource
    def conectar_groq():
        return Groq(api_key=os.environ.get("GROQ_API_KEY"))

    try:
        cliente = conectar_groq()

        if "historial" not in st.session_state:
            st.session_state.historial = []

        for mensaje in st.session_state.historial:
            with st.chat_message(mensaje["role"]):
                st.markdown(mensaje["content"])

        pregunta = st.chat_input("Escribe tu pregunta sobre la investigación...")

        if pregunta:
            st.session_state.historial.append(
                {"role": "user", "content": pregunta}
            )

            with st.chat_message("user"):
                st.markdown(pregunta)

            mensajes = [
                {
                    "role": "system",
                    "content": instruccion
                }
            ] + st.session_state.historial

            respuesta = cliente.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=mensajes,
                temperature=0.2,
                max_tokens=2048
            )

            texto_respuesta = respuesta.choices[0].message.content

            st.session_state.historial.append(
                {"role": "assistant", "content": texto_respuesta}
            )

            with st.chat_message("assistant"):
                st.markdown(texto_respuesta)

    except Exception as e:
        st.error(f"No fue posible conectar con Groq: {e}")