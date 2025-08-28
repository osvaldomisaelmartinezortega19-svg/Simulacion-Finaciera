# sim_gradio_multiactivo_profesional.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gradio as gr
from scipy.stats import skew, kurtosis
import tempfile

np.random.seed(42)

# -----------------------------
# Funciones auxiliares
# -----------------------------
def limpiar_numero(texto):
    try:
        texto = str(texto).strip()
        if "," in texto and "." in texto:
            texto = texto.replace(",", "")
        elif "," in texto and "." not in texto:
            if texto.count(",") == 1 and len(texto.split(",")[-1]) <= 2:
                texto = texto.replace(",", ".")
            else:
                texto = texto.replace(",", "")
        return float(texto)
    except:
        return 0

def calcular_drawdown(series):
    cummax = np.maximum.accumulate(series)
    drawdown = (series - cummax)/cummax
    return drawdown

# -----------------------------
# Simulación de un activo
# -----------------------------
def simular_activo(activo, num_sim, inflacion, tasa_impuestos):
    capital = limpiar_numero(activo["capital"])
    rendimiento = limpiar_numero(activo["rendimiento"])/100
    contribucion = limpiar_numero(activo["contribucion"])
    años = int(activo["años"])
    desviacion = rendimiento * 0.2
    inflacion = inflacion / 100
    tasa_impuestos = tasa_impuestos / 100

    simulaciones = []
    for _ in range(num_sim):
        valores = [capital]
        for t in range(1, años+1):
            r = np.random.normal(rendimiento, desviacion)
            ganancia = valores[-1]*r
            impuestos = ganancia * tasa_impuestos
            nuevo_valor = valores[-1] + ganancia - impuestos + contribucion
            valores.append(nuevo_valor)
        simulaciones.append(valores[1:])
    simulaciones = np.array(simulaciones)
    finales_reales = simulaciones[:,-1]/((1+inflacion)**años)
    promedio = simulaciones.mean(axis=0)/((1+inflacion)**np.arange(1,años+1))
    return simulaciones, finales_reales, promedio

# -----------------------------
# Estadísticas de un activo
# -----------------------------
def calcular_estadisticas(finales_reales, nombre):
    var_5 = np.percentile(finales_reales,5)
    var_1 = np.percentile(finales_reales,1)
    cvar_5 = finales_reales[finales_reales <= var_5].mean()
    cvar_1 = finales_reales[finales_reales <= var_1].mean()
    volatilidad = np.std(finales_reales)
    varianza = np.var(finales_reales)
    skewness = skew(finales_reales)
    kurt_val = kurtosis(finales_reales)
    sharpe = np.mean(finales_reales)/volatilidad if volatilidad>0 else 0
    max_drawdown = min(calcular_drawdown(finales_reales))
    calmar = np.mean(finales_reales)/abs(max_drawdown) if max_drawdown !=0 else 0
    return {
        "Activo": nombre,
        "Media ($)": finales_reales.mean(),
        "Mediana ($)": np.median(finales_reales),
        "Min ($)": finales_reales.min(),
        "Max ($)": finales_reales.max(),
        "Desv.Std ($)": volatilidad,
        "Varianza ($)": varianza,
        "Skewness": skewness,
        "Kurtosis": kurt_val,
        "VaR 5% ($)": var_5,
        "CVaR 5% ($)": cvar_5,
        "VaR 1% ($)": var_1,
        "CVaR 1% ($)": cvar_1,
        "Sharpe ratio": sharpe,
        "Max Drawdown": max_drawdown,
        "Calmar ratio": calmar
    }

# -----------------------------
# Función principal
# -----------------------------
def simular_montecarlo(df_activos, num_sim=200, inflacion=3.0, tasa_impuestos=10.0):
    resultados = []
    fig, axs = plt.subplots(2,2, figsize=(15,10))
    
    # Conteo por categoría para pastel
    categorias = df_activos['categoria'].value_counts()
    
    for idx, row in df_activos.iterrows():
        activo = row.to_dict()
        simulaciones, finales_reales, promedio = simular_activo(activo, int(num_sim), inflacion, tasa_impuestos)
        stats = calcular_estadisticas(finales_reales, activo["nombre"])
        resultados.append(stats)
        
        # Gráfica 1: Evolución promedio
        axs[0,0].plot(range(1,int(activo["años"])+1), promedio, label=f"{activo['nombre']} ({activo['categoria']})", marker='o')
        axs[0,0].set_title("Promedio ajustado por inflación")
        axs[0,0].set_xlabel("Años"); axs[0,0].set_ylabel("Valor ($)")
        axs[0,0].grid(True)
        
        # Gráfica 2: Histograma
        axs[0,1].hist(finales_reales, bins=30, alpha=0.6, label=activo["nombre"])
        axs[0,1].set_title("Distribución resultados finales")
        axs[0,1].set_xlabel("Valor ($)"); axs[0,1].set_ylabel("Frecuencia")
        
        # Gráfica 3: Boxplot
        axs[1,0].boxplot(finales_reales, positions=[idx], labels=[activo["nombre"]])
        axs[1,0].set_title("Boxplot por activo")
        axs[1,0].set_ylabel("Valor ($)")
        
        # Gráfica 4: Drawdown promedio
        drawdown = calcular_drawdown(np.mean(simulaciones,axis=0))
        axs[1,1].plot(range(1,len(drawdown)+1), drawdown, label=activo["nombre"])
        axs[1,1].set_title("Drawdown promedio")
        axs[1,1].set_xlabel("Años"); axs[1,1].set_ylabel("Drawdown")
        axs[1,1].grid(True)
    
    axs[0,0].legend(); axs[0,1].legend(); axs[1,1].legend()
    plt.tight_layout()
    
    df_resultados = pd.DataFrame(resultados)
    
    # -----------------------------
    # Gráfico de pastel del portafolio
    # -----------------------------
    fig_pie, ax_pie = plt.subplots()
    ax_pie.pie(categorias.values, labels=categorias.index, autopct='%1.1f%%', startangle=90)
    ax_pie.set_title("Distribución del portafolio por categoría")
    
    # Guardar CSV temporal
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmpfile:
        df_resultados.to_csv(tmpfile.name, index=False)
        ruta_csv = tmpfile.name
    
    return fig, fig_pie, df_resultados, ruta_csv

# -----------------------------
# Interfaz Gradio
# -----------------------------
iface = gr.Interface(
    fn=simular_montecarlo,
    inputs=[
        gr.Dataframe(
            label="Activos",
            headers=["nombre","capital","rendimiento","años","contribucion","categoria"],
            datatype=["str","number","number","number","number","str"],
            row_count=8,
            value=[
                ["Bono gubernamental", 10000, 5, 10, 1000, "Renta fija"],
                ["Pagaré bancario", 5000, 4, 5, 500, "Renta fija"],
                ["Acciones Apple", 8000, 12, 10, 500, "Renta variable"],
                ["ETF S&P500", 10000, 10, 10, 800, "Renta variable"],
                ["Fondo dinero", 5000, 3, 5, 200, "Liquidez"],
                ["Cuenta ahorro", 3000, 2, 5, 100, "Liquidez"],
                ["Bienes raíces", 20000, 8, 15, 1000, "Alternativos"],
                ["Oro", 10000, 6, 10, 500, "Alternativos"]
            ]
        ),
        gr.Number(label="Número de simulaciones", value=200),
        gr.Number(label="Inflación anual (%)", value=3.0),
        gr.Number(label="Tasa de impuestos (%)", value=10.0)
    ],
    outputs=[
        gr.Plot(label="Gráficas de evolución, histogramas y drawdown"),
        gr.Plot(label="Portafolio por categoría"),
        gr.Dataframe(label="Resultados estadísticos"),
        gr.File(label="Descargar CSV")
    ],
    title="Simulador Monte Carlo Multiactivo Profesional",
    description="Simulador avanzado de inversión Monte Carlo con gráficas, portafolio por categoría y estadísticas completas."
)

iface.launch()
