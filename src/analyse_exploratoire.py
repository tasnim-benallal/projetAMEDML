# analyse_exploratoire.py
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer


def display_missing_values(df):
    """
    Affiche le taux de valeurs manquantes (%) par colonne,
    séparé en numériques et catégorielles (détectées automatiquement).
    """
    # Détection auto des colonnes (évite d'utiliser des variables globales)
    col_categoricals = df.select_dtypes(include=["object", "category", "string"]).columns
    col_numericals   = df.select_dtypes(include=["number"]).columns

    var_manquante = df.isnull().mean() * 100

    var_manquante_num = var_manquante[col_numericals].sort_values(ascending=False)
    var_manquante_cat = var_manquante[col_categoricals].sort_values(ascending=False)

    print("\nTaux de valeurs manquantes — Variables numériques :\n")
    print(var_manquante_num.to_frame("Taux (%)").round(2))

    print("\nTaux de valeurs manquantes — Variables catégorielles :\n")
    print(var_manquante_cat.to_frame("Taux (%)").round(2))


def imputation_regression(df, target):
    """
    Impute les valeurs manquantes de 'target' par régression.
    Variables explicatives = toutes les autres colonnes (num + cat).
    - Ignore les lignes incomplètes côté features via un pipeline d'imputation simple.
    - Encode les catégorielles (OneHot).
    Retourne une copie du DataFrame avec la colonne imputée.
    """
    data = df.copy()

    # Si pas de NaN dans la cible, on renvoie tel quel
    if not data[target].isna().any():
        print(f"Aucune valeur manquante dans {target}")
        return data

    # Séparation train (cible non manquante) / miss (cible manquante)
    mask_miss = data[target].isna()
    df_train  = data.loc[~mask_miss].copy()
    df_miss   = data.loc[mask_miss].copy()

    # Prédicteurs = toutes les autres colonnes
    predictors = [c for c in data.columns if c != target]

    # Détection types
    col_num = df_train[predictors].select_dtypes(include=['number']).columns.tolist()
    col_cat = [c for c in predictors if c not in col_num]

    # Pipelines d'imputation/encodage pour X
    num_pipe = Pipeline(steps=[('imputer', SimpleImputer(strategy='mean'))])
    cat_pipe = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    preproc = ColumnTransformer(
        transformers=[
            ('num', num_pipe, col_num),
            ('cat', cat_pipe, col_cat)
        ],
        remainder='drop'
    )

    model = LinearRegression()

    pipe = Pipeline(steps=[
        ('preproc', preproc),
        ('reg', model)
    ])

    # Entraînement (X = autres colonnes, y = target connue)
    X_train = df_train[predictors]
    y_train = df_train[target]

    if len(X_train) == 0:
        print(f"⚠ Pas d'observations d'entraînement disponibles pour {target}. Aucune imputation.")
        return data

    pipe.fit(X_train, y_train)

    # Prédiction sur lignes manquantes (les NaN dans X_miss seront gérés par le pipeline)
    X_miss = df_miss[predictors]
    y_pred = pipe.predict(X_miss)

    # Imputation
    data.loc[mask_miss, target] = y_pred
    print(f"{mask_miss.sum()} valeur(s) imputée(s) pour '{target}'.")
    return data


def is_outlier(df, column):
    """
    Retourne une série 0/1 indiquant si l'observation est un outlier (règle IQR*1.5).
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    low  = Q1 - 1.5 * IQR
    high = Q3 + 1.5 * IQR
    return ((df[column] < low) | (df[column] > high)).astype(int)
