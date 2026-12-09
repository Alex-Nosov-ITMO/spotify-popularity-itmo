"""Сквозной расчёт этапов 2–4: очистка, EDA, гипотезы, модели. Пишет JSON и рисунки."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "этап1" / "data" / "spotify_tracks.csv"
CLEAN = ROOT / "data" / "spotify_tracks_clean.csv"
FIG2 = ROOT / "этап2" / "рисунки"
FIG3 = ROOT / "этап3" / "рисунки"
FIG4 = ROOT / "этап4" / "рисунки"
FIG5 = ROOT / "этап5" / "рисунки"
SUMMARY = ROOT / "summary.json"

NUM_AUDIO = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_min",
]
SEED = 42
PALETTE = {"teal": "#2A9D8F", "navy": "#1B3A4B", "sand": "#E9C46A", "coral": "#E76F51"}


def iqr_fences(s: pd.Series, k: float = 1.5):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return float(q1), float(q3), float(iqr), float(q1 - k * iqr), float(q3 + k * iqr)


def cliff_delta(x, y) -> float:
    """Cliff's δ ≈ 2U/(n1 n2) − 1, знак: P(x>y) − P(x<y). x = группа «лечения»."""
    x = np.asarray(x)
    y = np.asarray(y)
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return float(2 * u / (len(x) * len(y)) - 1)


def median_diff_ci(a, b, n_boot=400, seed=SEED):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    diffs = []
    for _ in range(n_boot):
        aa = rng.choice(a, size=len(a), replace=True)
        bb = rng.choice(b, size=len(b), replace=True)
        diffs.append(np.median(aa) - np.median(bb))
    diffs = np.array(diffs)
    return float(np.median(a) - np.median(b)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def setup_style():
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "font.size": 10,
        }
    )


def savefig(*paths: Path):
    if not paths:
        return
    plt.tight_layout()
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, bbox_inches="tight")
    plt.close()


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    before = {"rows": int(raw.shape[0]), "cols": int(raw.shape[1])}
    notes = {}

    df = raw.copy()
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    miss_name = df[["artists", "album_name", "track_name"]].isna().any(axis=1)
    notes["dropped_missing_names"] = int(miss_name.sum())
    df = df.loc[~miss_name].copy()

    notes["full_row_dups"] = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()
    notes["after_row_dedup"] = int(df.shape[0])

    notes["track_id_dups_before"] = int(df["track_id"].duplicated().sum())
    notes["unique_track_id_before"] = int(df["track_id"].nunique())

    n_genre_per_id = df.groupby("track_id")["track_genre"].nunique()
    notes["ids_multi_genre"] = int((n_genre_per_id > 1).sum())

    df["n_genres"] = df.groupby("track_id")["track_genre"].transform("nunique")
    df["multi_genre"] = df["n_genres"].gt(1)

    # CSV отсортирован по жанру: keep='first' без перемешивания отдаёт всем мультижанровым
    # трекам ранний ярлык (acoustic и т.п.). Перемешиваем, затем одна строка на track_id.
    genre_lists = df.groupby("track_id")["track_genre"].agg(lambda s: "|".join(sorted(set(s))))
    df = df.sample(frac=1, random_state=SEED).drop_duplicates(subset=["track_id"], keep="first").copy()
    df["genres_all"] = df["track_id"].map(genre_lists)
    df["duration_min"] = df["duration_ms"] / 60000.0
    df["explicit_int"] = df["explicit"].astype(int)
    df["mode"] = df["mode"].astype(int)

    after = {"rows": int(df.shape[0]), "cols": int(df.shape[1])}
    notes["before"] = before
    notes["after"] = after
    return df, notes


def inventory(df: pd.DataFrame) -> list[dict]:
    rows = []
    roles = {
        "track_id": "id, не в модель",
        "artists": "текст, не в модель",
        "album_name": "текст, не в модель",
        "track_name": "текст, не в модель",
        "popularity": "Y",
        "duration_ms": "число, дубль duration_min",
        "duration_min": "число, признак",
        "explicit": "категория/бинарный",
        "explicit_int": "бинарный признак",
        "danceability": "число, признак",
        "energy": "число, признак",
        "key": "категория (тональность)",
        "loudness": "число, признак",
        "mode": "бинарный (мажор/минор)",
        "speechiness": "число, признак",
        "acousticness": "число, признак",
        "instrumentalness": "число, признак",
        "liveness": "число, признак",
        "valence": "число, признак",
        "tempo": "число, признак",
        "time_signature": "категория",
        "track_genre": "категория, основной жанр после дедупа",
        "n_genres": "число жанровых ярлыков",
        "multi_genre": "флаг",
        "genres_all": "служебное",
    }
    for col in df.columns:
        s = df[col]
        rows.append(
            {
                "field": col,
                "dtype": str(s.dtype),
                "missing_pct": round(float(s.isna().mean() * 100), 4),
                "nunique": int(s.nunique(dropna=True)),
                "role": roles.get(col, ""),
            }
        )
    return rows


def numeric_describe(df: pd.DataFrame) -> dict:
    cols = NUM_AUDIO + ["popularity"]
    out = {}
    for c in cols:
        s = df[c]
        q1, q3, iqr, lo, hi = iqr_fences(s)
        out[c] = {
            "mean": float(s.mean()),
            "median": float(s.median()),
            "std": float(s.std()),
            "min": float(s.min()),
            "p25": float(s.quantile(0.25)),
            "p75": float(s.quantile(0.75)),
            "max": float(s.max()),
            "skew": float(s.skew()),
            "kurtosis": float(s.kurtosis()),
            "iqr_low": lo,
            "iqr_high": hi,
            "n_below_iqr": int(s.lt(lo).sum()),
            "n_above_iqr": int(s.gt(hi).sum()),
        }
    return out


def eda_plots(df: pd.DataFrame):
    FIG2.mkdir(parents=True, exist_ok=True)
    FIG5.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, col, title in zip(
        axes.ravel(),
        ["popularity", "loudness", "danceability", "instrumentalness"],
        ["Популярность, 0–100", "Громкость, дБ", "Танцевальность, 0–1", "Инструментальность, 0–1"],
    ):
        sns.histplot(df[col], bins=40, color=PALETTE["teal"], edgecolor="white", ax=ax)
        ax.set_title(title)
        ax.set_xlabel("")
    fig.suptitle("Распределения целевой и ключевых аудиопризнаков", y=1.02, fontsize=14)
    savefig(FIG2 / "01_hist_key.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, col in zip(axes, ["duration_min", "loudness", "tempo"]):
        sns.boxplot(y=df[col], color=PALETTE["teal"], ax=ax, fliersize=1)
        ax.set_title(col)
        ax.set_ylabel("")
    fig.suptitle("Ящики: длительность, громкость, темп (IQR как диагностика, не удаление)", y=1.03)
    savefig(FIG2 / "02_box_outliers.png")

    top = df["track_genre"].value_counts().head(15)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=top.values, y=top.index, color=PALETTE["navy"], ax=ax)
    ax.set_xlabel("Число треков")
    ax.set_title("Топ-15 жанров после дедупликации track_id")
    savefig(FIG2 / "03_genre_counts.png")

    med_genre = df.groupby("track_genre")["popularity"].median().sort_values(ascending=False)
    top_med = pd.concat([med_genre.head(8), med_genre.tail(8)])
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [PALETTE["coral"] if g in med_genre.head(8).index else PALETTE["navy"] for g in top_med.index]
    sns.barplot(x=top_med.values, y=top_med.index, palette=colors, ax=ax, hue=top_med.index, legend=False)
    ax.set_xlabel("Медианная популярность")
    ax.set_title("Жанры с самой высокой и самой низкой медианной популярностью")
    savefig(FIG2 / "04_genre_median_pop.png", FIG5 / "02_genre_median_pop.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sample = df.sample(8000, random_state=SEED)
    sns.scatterplot(data=sample, x="loudness", y="popularity", s=12, alpha=0.25, color=PALETTE["teal"], ax=axes[0])
    axes[0].set_title("Громкость и популярность (8 тыс. точек)")
    sns.scatterplot(data=sample, x="danceability", y="popularity", s=12, alpha=0.25, color=PALETTE["navy"], ax=axes[1])
    axes[1].set_title("Танцевальность и популярность (8 тыс. точек)")
    savefig(FIG2 / "05_scatter_y.png")

    corr_cols = NUM_AUDIO + ["popularity", "explicit_int", "mode"]
    pear = df[corr_cols].corr(method="pearson")
    spear = df[corr_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(spear, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, square=True)
    ax.set_title("Корреляции Спирмена: аудиопризнаки и популярность")
    savefig(FIG2 / "06_heatmap_spearman.png", FIG5 / "03_heatmap.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=df, x="explicit", y="popularity", color=PALETTE["sand"], ax=ax, fliersize=1)
    ax.set_title("Популярность и explicit-метка")
    savefig(FIG2 / "07_explicit_box.png")

    return {
        "spearman_with_y": {c: float(spear.loc[c, "popularity"]) for c in corr_cols if c != "popularity"},
        "pearson_energy_loudness": float(pear.loc["energy", "loudness"]),
        "pearson_energy_acoustic": float(pear.loc["energy", "acousticness"]),
        "top_genres": top.head(8).to_dict(),
        "genre_median_head": med_genre.head(8).round(2).to_dict(),
        "genre_median_tail": med_genre.tail(8).round(2).to_dict(),
    }


def hypotheses(df: pd.DataFrame) -> dict:
    FIG3.mkdir(parents=True, exist_ok=True)
    loud_med = float(df["loudness"].median())
    loud = df.loc[df["loudness"] >= loud_med, "popularity"]
    quiet = df.loc[df["loudness"] < loud_med, "popularity"]
    u1 = stats.mannwhitneyu(loud, quiet, alternative="greater")
    d1 = cliff_delta(loud, quiet)
    md1, lo1, hi1 = median_diff_ci(loud, quiet)

    danc = stats.spearmanr(df["danceability"], df["popularity"], alternative="greater")

    inst_cut = float(df["instrumentalness"].median())
    high_i = df.loc[df["instrumentalness"] >= inst_cut, "popularity"]
    low_i = df.loc[df["instrumentalness"] < inst_cut, "popularity"]
    u3 = stats.mannwhitneyu(high_i, low_i, alternative="less")
    d3 = cliff_delta(high_i, low_i)
    md3, lo3, hi3 = median_diff_ci(high_i, low_i)

    pvals = np.array([u1.pvalue, danc.pvalue, u3.pvalue])
    bh_p = stats.false_discovery_control(pvals, method="bh")
    order = np.argsort(pvals)
    holm_p = np.empty_like(pvals)
    m = 3
    prev = 0.0
    for rank, idx in enumerate(order, start=1):
        adj = min(1.0, pvals[idx] * (m - rank + 1))
        adj = max(adj, prev)
        holm_p[idx] = adj
        prev = adj

    big = df["track_genre"].value_counts().head(6).index.tolist()
    within = {}
    for g in big:
        sub = df.loc[df["track_genre"] == g]
        r, p = stats.spearmanr(sub["loudness"], sub["popularity"])
        within[g] = {"n": int(len(sub)), "rho": float(r), "p": float(p)}

    rng = np.random.default_rng(SEED)
    sh = {}
    for name, s in [("loud", loud), ("quiet", quiet), ("popularity", df["popularity"])]:
        sample = rng.choice(s.to_numpy(), size=min(2000, len(s)), replace=False)
        stat, p = stats.shapiro(sample)
        sh[name] = {"W": float(stat), "p": float(p)}

    fig, ax = plt.subplots(figsize=(7, 4.5))
    plot_df = pd.DataFrame(
        {
            "Популярность": pd.concat([loud, quiet], ignore_index=True),
            "Группа": ["Медиана и выше"] * len(loud) + ["Ниже медианы"] * len(quiet),
        }
    )
    sns.boxplot(
        data=plot_df,
        x="Группа",
        y="Популярность",
        hue="Группа",
        palette=[PALETTE["coral"], PALETTE["navy"]],
        ax=ax,
        legend=False,
        fliersize=1,
    )
    ax.set_xlabel("")
    ax.set_title("Популярность треков по группам громкости")
    savefig(FIG3 / "01_loud_vs_quiet.png", FIG5 / "04_hyp_loud.png")

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    plot_df = pd.DataFrame(
        {
            "Популярность": pd.concat([high_i, low_i], ignore_index=True),
            "Группа": ["Медиана и выше\nпо инструментальности"] * len(high_i)
            + ["Ниже медианы\nинструментальности"] * len(low_i),
        }
    )
    sns.boxplot(
        data=plot_df,
        x="Группа",
        y="Популярность",
        hue="Группа",
        palette=[PALETTE["navy"], PALETTE["teal"]],
        ax=ax,
        legend=False,
        fliersize=1,
        width=0.55,
    )
    ax.set_xlabel("")
    ax.set_title("Популярность треков по группам инструментальности")
    savefig(FIG3 / "02_instrumental.png", FIG5 / "05_hyp_instrumental.png")

    return {
        "loudness_median_split": loud_med,
        "n_loud": int(len(loud)),
        "n_quiet": int(len(quiet)),
        "median_pop_loud": float(loud.median()),
        "median_pop_quiet": float(quiet.median()),
        "mw_loud_U": float(u1.statistic),
        "mw_loud_p": float(u1.pvalue),
        "cliff_loud": d1,
        "median_diff_loud": md1,
        "median_diff_loud_ci": [lo1, hi1],
        "spearman_dance_rho": float(danc.statistic),
        "spearman_dance_p": float(danc.pvalue),
        "inst_median_split": inst_cut,
        "n_high_inst": int(len(high_i)),
        "n_low_inst": int(len(low_i)),
        "median_pop_high_inst": float(high_i.median()),
        "median_pop_low_inst": float(low_i.median()),
        "mw_inst_U": float(u3.statistic),
        "mw_inst_p": float(u3.pvalue),
        "cliff_inst": d3,
        "median_diff_inst": md3,
        "median_diff_inst_ci": [lo3, hi3],
        "p_raw": [float(x) for x in pvals],
        "p_holm": [float(x) for x in holm_p],
        "p_bh": [float(x) for x in bh_p],
        "shapiro_subsample": sh,
        "within_genre_loudness": within,
    }


def models(df: pd.DataFrame) -> dict:
    FIG4.mkdir(parents=True, exist_ok=True)
    work = df.copy()
    y = work["popularity"].to_numpy()
    num = NUM_AUDIO + ["explicit_int", "mode", "n_genres"]
    cat = ["track_genre"]
    X = work[num + cat]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    freq = X_train["track_genre"].value_counts()
    keep = set(freq[freq >= 200].index)
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train["track_genre"] = X_train["track_genre"].where(X_train["track_genre"].isin(keep), "other")
    X_test["track_genre"] = X_test["track_genre"].where(X_test["track_genre"].isin(keep), "other")

    pre_lin = ColumnTransformer(
        [
            ("num", StandardScaler(), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ]
    )
    pre_tree = ColumnTransformer(
        [
            ("num", "passthrough", num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ]
    )

    dummy = DummyRegressor(strategy="mean")
    lin = Pipeline([("pre", pre_lin), ("model", LinearRegression())])
    ridge = Pipeline([("pre", pre_lin), ("model", Ridge(alpha=1.0, random_state=SEED))])
    tree = Pipeline(
        [
            ("pre", pre_tree),
            ("model", DecisionTreeRegressor(max_depth=8, min_samples_leaf=80, random_state=SEED)),
        ]
    )
    forest = Pipeline(
        [
            ("pre", pre_tree),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=120,
                    max_depth=12,
                    min_samples_leaf=40,
                    random_state=SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    def eval_model(est):
        scores = cross_val_score(est, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
        est.fit(X_train, y_train)
        pred_tr = est.predict(X_train)
        pred_te = est.predict(X_test)
        row = {
            "mae_train": float(mean_absolute_error(y_train, pred_tr)),
            "mae_test": float(mean_absolute_error(y_test, pred_te)),
            "rmse_train": float(mean_squared_error(y_train, pred_tr) ** 0.5),
            "rmse_test": float(mean_squared_error(y_test, pred_te) ** 0.5),
            "r2_train": float(r2_score(y_train, pred_tr)),
            "r2_test": float(r2_score(y_test, pred_te)),
            "cv_mae_mean": float(-scores.mean()),
            "cv_mae_std": float(scores.std()),
        }
        return row, pred_te

    results = {}
    preds = {}
    estimators = {"dummy": dummy, "linear": lin, "ridge": ridge, "tree": tree, "forest": forest}
    for name, estimator in estimators.items():
        results[name], preds[name] = eval_model(estimator)

    best = min(results, key=lambda name: results[name]["cv_mae_mean"])

    ohe = lin.named_steps["pre"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(cat))
    feat_names = num + cat_names
    coefs = lin.named_steps["model"].coef_
    coef_df = pd.DataFrame({"feature": feat_names, "coef": coefs})
    coef_df["abs"] = coef_df["coef"].abs()
    top_coef = coef_df.sort_values("abs", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=top_coef, y="feature", x="coef", color=PALETTE["navy"], ax=ax)
    ax.set_title("Линейная регрессия: крупнейшие коэффициенты (признаки масштабированы)")
    ax.axvline(0, color="grey", lw=0.8)
    savefig(FIG4 / "01_linear_coefs.png")

    fi = forest.named_steps["model"].feature_importances_
    ohe_f = forest.named_steps["pre"].named_transformers_["cat"]
    feat_f = num + list(ohe_f.get_feature_names_out(cat))
    fi_df = pd.DataFrame({"feature": feat_f, "importance": fi}).sort_values("importance", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=fi_df, y="feature", x="importance", color=PALETTE["teal"], ax=ax)
    ax.set_title("Случайный лес: важность признаков")
    savefig(FIG4 / "02_forest_importance.png", FIG5 / "06_forest_importance.png")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, preds[best], s=8, alpha=0.2, color=PALETTE["teal"])
    ax.plot([0, 100], [0, 100], color=PALETTE["coral"], lw=1.5)
    ax.set_xlabel("Фактическая популярность")
    ax.set_ylabel("Прогноз популярности")
    ax.set_title("Факт и прогноз лучшей модели на тесте")
    ax.set_xlim(0, 100)
    savefig(FIG4 / "03_pred_vs_actual.png", FIG5 / "07_pred_vs_actual.png")

    names = ["dummy", "linear", "ridge", "tree", "forest"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(names, [results[n]["mae_test"] for n in names], color=PALETTE["navy"])
    ax.set_ylabel("MAE на тесте")
    ax.set_title("Ошибка в пунктах популярности: все модели лучше среднего, запас небольшой")
    savefig(FIG4 / "04_mae_compare.png", FIG5 / "08_mae_compare.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = pd.qcut(df["instrumentalness"], q=5, duplicates="drop")
    tmp = df.assign(bin=bins).groupby("bin", observed=True)["popularity"].median()
    ax.plot(range(len(tmp)), tmp.values, marker="o", color=PALETTE["coral"], lw=2)
    ax.set_xticks(range(len(tmp)))
    ax.set_xticklabels([str(i + 1) for i in range(len(tmp))])
    ax.set_xlabel("Квинтиль instrumentalness (1 — меньше инструментала)")
    ax.set_ylabel("Медианная популярность")
    ax.set_title("Чем больше инструментала, тем ниже медианная популярность")
    savefig(FIG5 / "01_instrumental_quintiles.png")

    return {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_genre_kept": int(len(keep)),
        "results": results,
        "best": best,
        "top_linear_coefs": top_coef.round(4).to_dict(orient="records"),
        "top_forest_importance": fi_df.round(4).to_dict(orient="records"),
        "y_test_mean": float(np.mean(y_test)),
        "y_train_mean": float(np.mean(y_train)),
    }


def main():
    setup_style()
    raw = pd.read_csv(RAW)
    df, notes = clean(raw)
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN, index=False)

    inv = inventory(df)
    num = numeric_describe(df)
    eda = eda_plots(df)
    hyp = hypotheses(df)
    mod = models(df)

    cat_freq = {
        "explicit": df["explicit"].value_counts(normalize=True).round(4).to_dict(),
        "mode": df["mode"].value_counts(normalize=True).round(4).to_dict(),
        "n_genres": int(df["track_genre"].nunique()),
        "multi_genre_share": float(df["multi_genre"].mean()),
    }

    summary = {
        "clean": notes,
        "inventory": inv,
        "numeric": num,
        "eda": eda,
        "categorical": cat_freq,
        "hypotheses": hyp,
        "models": mod,
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", SUMMARY, CLEAN)


if __name__ == "__main__":
    main()
