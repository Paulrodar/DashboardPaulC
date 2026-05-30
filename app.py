import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.datasets import load_iris

# --------------------------------------------------
# Configuración de página
# --------------------------------------------------
st.set_page_config(
    page_title="Iris Dashboard",
    page_icon="🌸",
    layout="wide"
)

# --------------------------------------------------
# Carga de datos
# --------------------------------------------------
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = [
    iris.target_names[i]
    for i in iris.target
]

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
st.sidebar.title("Filtros")

species = st.sidebar.multiselect(
    "Selecciona especies",
    options=df["species"].unique(),
    default=df["species"].unique()
)

filtered_df = df[df["species"].isin(species)]

# --------------------------------------------------
# Header
# --------------------------------------------------
st.title("🌸 Iris Dataset Dashboard")
st.markdown(
    """
    Dashboard interactivo para explorar el dataset Iris.
    """
)

# --------------------------------------------------
# KPIs
# --------------------------------------------------
col1, col2, col3, col4 = st.columns(4)

col1.metric("Registros", len(filtered_df))
col2.metric("Especies", filtered_df["species"].nunique())
col3.metric(
    "Sepal Length Prom.",
    round(filtered_df["sepal length (cm)"].mean(), 2)
)
col4.metric(
    "Petal Length Prom.",
    round(filtered_df["petal length (cm)"].mean(), 2)
)

st.divider()

# --------------------------------------------------
# Visualizaciones
# --------------------------------------------------
left, right = st.columns(2)

with left:

    fig_scatter = px.scatter(
        filtered_df,
        x="sepal length (cm)",
        y="petal length (cm)",
        color="species",
        color_discrete_sequence=px.colors.sequential.Viridis,
        title="Relación entre Sépalo y Pétalo"
    )

    st.plotly_chart(
        fig_scatter,
        use_container_width=True
    )

with right:

    fig_box = px.box(
        filtered_df,
        x="species",
        y="sepal width (cm)",
        color="species",
        color_discrete_sequence=px.colors.sequential.Viridis,
        title="Distribución del ancho del sépalo"
    )

    st.plotly_chart(
        fig_box,
        use_container_width=True
    )

# --------------------------------------------------
# Matriz de dispersión
# --------------------------------------------------
fig_matrix = px.scatter_matrix(
    filtered_df,
    dimensions=iris.feature_names,
    color="species",
    color_discrete_sequence=px.colors.sequential.Viridis,
    title="Matriz de relaciones"
)

fig_matrix.update_traces(diagonal_visible=False)

st.plotly_chart(
    fig_matrix,
    use_container_width=True
)

# --------------------------------------------------
# Tabla
# --------------------------------------------------
st.subheader("Datos")

st.dataframe(
    filtered_df,
    use_container_width=True,
    height=400
)
