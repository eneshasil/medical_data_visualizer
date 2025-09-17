import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1
df = pd.read_csv("medical_examination.csv")

# 2
bmi = df["weight"] / ((df["height"] / 100) ** 2)
df["overweight"] = pd.Series([1 if bmi > 25 else 0 for bmi in bmi])

# 3
df["cholesterol"] = pd.Series([0 if x == 1 else 1 for x in df["cholesterol"]])
df["gluc"] = pd.Series([0 if x == 1 else 1 for x in df["gluc"]])


# 4
def draw_cat_plot():
    # 5
    features = ["cholesterol", "gluc", "smoke", "alco", "active", "overweight"]
    df_cat = pd.melt(
        df,
        id_vars=["cardio"],
        value_vars=features,
        var_name="variable",
        value_name="value",
    )

    # 6
    df_cat = (
        df_cat.groupby(["cardio", "variable", "value"]).size().reset_index(name="total")
    )

    # 7
    g = sns.catplot(
        data=df_cat, x="variable", y="total", hue="value", col="cardio", kind="bar"
    )
    # 8
    fig = g.fig

    # 9
    fig.savefig("catplot.png")
    return fig


# 10
def draw_heat_map():
    # 11
    df_heat = df[
        (df["ap_lo"] <= df["ap_hi"])
        & (
            (df["height"] >= df["height"].quantile(0.025))
            & (df["height"] <= df["height"].quantile(0.975))
        )
        & (
            (df["weight"] >= df["weight"].quantile(0.025))
            & (df["weight"] <= df["weight"].quantile(0.975))
        )
    ]

    # 12
    corr = df_heat.corr()
    # 13
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 14
    fig, ax = plt.subplots(figsize=(11, 9))

    # 15

    sns.heatmap(
        corr,
        mask=mask,
        cmap="coolwarm",
        vmax=0.24,
        vmin=-0.08,
        fmt=".1f",
        center=0,
        annot=True,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.5},
        ax=ax,
    )
    # 16
    fig.savefig("heatmap.png")
    return fig
