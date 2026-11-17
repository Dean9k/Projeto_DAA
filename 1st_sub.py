"""
DAA 2026/2027 - 1.ª SUBMISSÃO (1st_sub): árvore de decisão (baseline)

Data: novembro de 2026  |  Dados: V4 (dados/dataset_train_V4.csv, dados/dataset_test_V4.csv)
Resultado Kaggle (Macro F1 público): ________   |   Macro F1 validação cruzada: ________

FEATURES
  - Todas as colunas da V4 exceto PID, HHID e AGE_RANGE (alvo).
  - Numéricas (incluem binárias e ordinais já codificadas): usadas diretamente, com NaN
    (a árvore do scikit-learn >= 1.3 trata os NaN sozinha).
  - 22 nominais: one-hot encoding dentro do pipeline; NaN = categoria própria;
    categorias que só aparecem no teste são ignoradas (handle_unknown="ignore").
  - Sem feature engineering, sem seleção de variáveis.

MODELO E HIPERPARÂMETROS
  - DecisionTreeClassifier(random_state=42).
  - Grelha testada com GridSearchCV (400 configurações):
        max_depth        ∈ {6, 8, 10, 12, None}       profundidade máxima
        min_samples_leaf ∈ {1, 5, 10, 20, 40}          mínimo de pessoas por folha (regularização)
        criterion        ∈ {"gini", "entropy"}         critério de divisão
        class_weight     ∈ {None, "balanced"}          pesos das classes
        max_features     ∈ {None, 0.5, 0.3, "sqrt"}    fração de variáveis consideradas em cada divisão
  - Escolhida a configuração com maior Macro F1 médio na validação cruzada.
  - Versão anterior (só max_depth x class_weight): melhor = max_depth 8, balanced, Macro F1 CV 0.4026.

VALIDAÇÃO
  - StratifiedKFold(n_splits=5, shuffle=True, random_state=42), métrica Macro F1.
  - Referência: classe mais frequente (DummyClassifier).

SAÍDAS
  - outputs_modelos/1st_sub.txt                     (relatório completo)
  - outputs_modelos/1st_sub_grelha.csv              (resultados das 14 configurações)
  - outputs_modelos/1st_sub_matriz_confusao.csv     (matriz de confusão out-of-fold)
  - submissoes/1st_sub.csv                          (RowId, AGE_RANGE; pela ordem das linhas do teste)

Uso (na raiz do projeto):  python 1st_sub.py
Não altera nenhum ficheiro de dados.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

if tuple(int(x) for x in sklearn.__version__.split(".")[:2]) < (1, 3):
    sys.exit(f"scikit-learn {sklearn.__version__}: é preciso >= 1.3 para a árvore aceitar NaN (pip install -U scikit-learn)")

TRAIN_PATH = os.path.join("dados", "dataset_train_V4.csv")
TEST_PATH = os.path.join("dados", "dataset_test_V4.csv")
OUT_DIR, SUB_DIR = "outputs_modelos", "submissoes"
SUB_PATH = os.path.join(SUB_DIR, "1st_sub.csv")
TARGET = "AGE_RANGE"
EXCLUIR = ["PID", "HHID", TARGET]
SEED = 42
AGE_LABELS = ["15-17", "18-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49",
              "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80-84", "85+"]
GRELHA = {
    "arvore__max_depth": [6, 8, 10, 12, None],
    "arvore__min_samples_leaf": [1, 5, 10, 20, 40],
    "arvore__criterion": ["gini", "entropy"],
    "arvore__class_weight": [None, "balanced"],
    "arvore__max_features": [None, 0.5, 0.3, "sqrt"],
}

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SUB_DIR, exist_ok=True)
LOG_PATH = os.path.join(OUT_DIR, "1st_sub.txt")
open(LOG_PATH, "w", encoding="utf-8").close()


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(text + "\n")


# ---------------- dados ----------------
train = pd.read_csv(TRAIN_PATH, low_memory=False)
test = pd.read_csv(TEST_PATH, low_memory=False)
features = [c for c in train.columns if c not in EXCLUIR]
nominais = [c for c in features if not pd.api.types.is_numeric_dtype(train[c])]
numericas = [c for c in features if c not in nominais]
assert [c for c in features] == [c for c in test.columns if c not in EXCLUIR], "Treino e teste com features diferentes"

X, y = train[features].copy(), train[TARGET].astype(int)
X_test = test[features].copy()
for d in (X, X_test):                      # nominais como texto simples; NaN vira a categoria "NaN"
    d[nominais] = d[nominais].astype(object).fillna("NaN")

log(f"scikit-learn {sklearn.__version__} | treino {X.shape} | teste {X_test.shape}")
log(f"Features: {len(numericas)} numéricas + {len(nominais)} nominais (one-hot) | excluídas: {EXCLUIR}")


def pipeline(**params):
    prep = ColumnTransformer([
        ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominais),
        ("num", "passthrough", numericas),
    ])
    return Pipeline([("prep", prep), ("arvore", DecisionTreeClassifier(random_state=SEED, **params))])


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# ---------------- referência: classe maioritária ----------------
dummy = cross_validate(DummyClassifier(strategy="most_frequent"), X[numericas].fillna(0), y, cv=cv, scoring="f1_macro")
log(f"\nReferência (prever sempre a classe mais frequente): Macro F1 = {dummy['test_score'].mean():.4f}")

# ---------------- procura de hiperparâmetros ----------------
n_conf = int(np.prod([len(v) for v in GRELHA.values()]))
log(f"\nGridSearchCV: {n_conf} configurações x 5 folds (pode demorar alguns minutos)...")
t0 = time.time()
gs = GridSearchCV(pipeline(), GRELHA, scoring="f1_macro", cv=cv, n_jobs=-1, return_train_score=True)
gs.fit(X, y)
log(f"Concluído em {(time.time() - t0) / 60:.1f} min")

res = pd.DataFrame(gs.cv_results_)
cols = [c for c in res.columns if c.startswith("param_")]
res = res[cols + ["mean_test_score", "std_test_score", "mean_train_score"]].sort_values("mean_test_score", ascending=False)
res.columns = [c.replace("param_arvore__", "") for c in cols] + ["f1_val", "f1_val_std", "f1_treino"]
for h in [c.replace("param_arvore__", "") for c in cols]:      # None aparece como NaN: mostrar como "None"
    res[h] = res[h].astype(object).where(res[h].notna(), "None").astype(str)
res.to_csv(os.path.join(OUT_DIR, "1st_sub_grelha.csv"), index=False)
log("\nTop 15 configurações (Macro F1):")
log(res.head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

log("\nEfeito de cada hiperparâmetro (melhor F1 de validação obtido com cada valor):")
for h in [c.replace("param_arvore__", "") for c in cols]:
    melhor_por_valor = res.groupby(h)["f1_val"].max().sort_values(ascending=False)
    log(f"   {h}: " + " | ".join(f"{k}={v:.4f}" for k, v in melhor_por_valor.items()))

params = {k.replace("arvore__", ""): v for k, v in gs.best_params_.items()}
melhor = res.iloc[0]
log(f"\nMelhor configuração: {params}")
log(f"   Macro F1 validação = {melhor['f1_val']:.4f} ± {melhor['f1_val_std']:.4f} (treino {melhor['f1_treino']:.4f})")
log(f"   Versão anterior: 0.4026 ± 0.0072 (treino 0.5181) -> ganho de {melhor['f1_val'] - 0.4026:+.4f}")

# ---------------- análise da melhor configuração (previsões out-of-fold) ----------------
oof = cross_val_predict(pipeline(**params), X, y, cv=cv, n_jobs=-1)
log(f"\nMacro F1 out-of-fold: {f1_score(y, oof, average='macro'):.4f}")
log("\nRelatório por classe (out-of-fold):")
log(classification_report(y, oof, target_names=AGE_LABELS, digits=3, zero_division=0))
cm = pd.DataFrame(confusion_matrix(y, oof), index=[f"real {l}" for l in AGE_LABELS],
                  columns=[f"prev {l}" for l in AGE_LABELS])
cm.to_csv(os.path.join(OUT_DIR, "1st_sub_matriz_confusao.csv"))
dist = np.abs(y.values - oof)
log(f"Distância entre classe prevista e real: exata {np.mean(dist == 0) * 100:.1f}% | "
    f"até 1 classe {np.mean(dist <= 1) * 100:.1f}% | até 2 classes {np.mean(dist <= 2) * 100:.1f}%")

# ---------------- modelo final e submissão ----------------
final = pipeline(**params).fit(X, y)
nomes = final.named_steps["prep"].get_feature_names_out()
imp = pd.Series(final.named_steps["arvore"].feature_importances_, index=nomes).sort_values(ascending=False)
log("\nTop 20 variáveis por importância (modelo final):")
log(imp.head(20).to_string(float_format=lambda v: f"{v:.4f}"))

prev = final.predict(X_test).astype(int)
sub = pd.DataFrame({"RowId": np.arange(len(X_test)), "AGE_RANGE": prev})
assert len(sub) == len(test), "Número de linhas diferente do teste"
if len(sub) != 3655:
    log(f"ATENÇÃO: a submissão tem {len(sub)} linhas, mas o Kaggle espera 3655")
assert sub["AGE_RANGE"].between(0, 15).all(), "Classes fora de 0-15"
sub.to_csv(SUB_PATH, index=False)
log(f"\nSubmissão guardada em {SUB_PATH} ({len(sub)} linhas, colunas {list(sub.columns)})")
log("Distribuição das previsões no teste:")
log(sub["AGE_RANGE"].value_counts().sort_index().to_string())