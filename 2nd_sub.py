"""
DAA 2026/2027 - 2.ª SUBMISSÃO (2nd_sub): Random Forest

Data: novembro de 2026  |  Dados: V4 (dados/dataset_train_V4.csv, dados/dataset_test_V4.csv)
Resultado Kaggle (Macro F1 público): ________   |   Macro F1 validação cruzada: ________

FEATURES (iguais à 1st_sub, para a comparação ser justa)
  - Todas as colunas da V4 exceto PID, HHID e AGE_RANGE (alvo).
  - Numéricas (incluem binárias e ordinais já codificadas): usadas diretamente, com NaN
    (o Random Forest do scikit-learn >= 1.4 trata os NaN sozinho).
  - 22 nominais: one-hot encoding dentro do pipeline; NaN = categoria própria;
    categorias que só aparecem no teste são ignoradas.

MODELO E HIPERPARÂMETROS
  - RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
  - Apenas 4 configurações (script leve):
        A: max_features="sqrt", min_samples_leaf=1
        B: max_features="sqrt", min_samples_leaf=3
        C: max_features=0.2,    min_samples_leaf=3
        D: max_features="sqrt", min_samples_leaf=3, class_weight="balanced_subsample"
  - Escolhida a configuração com maior Macro F1 médio na validação cruzada.

VALIDAÇÃO
  - StratifiedKFold(n_splits=5, shuffle=True, random_state=42), métrica Macro F1 (iguais à 1st_sub).
  - 1st_sub (árvore de decisão): Macro F1 CV 0.4106, Kaggle 0.37.

SAÍDAS
  - outputs_modelos/2nd_sub.txt          (relatório)
  - submissoes/2nd_sub.csv               (RowId, AGE_RANGE; pela ordem das linhas do teste)

Uso (na raiz do projeto):  python 2nd_sub.py
Não altera nenhum ficheiro de dados.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

if tuple(int(x) for x in sklearn.__version__.split(".")[:2]) < (1, 4):
    sys.exit(f"scikit-learn {sklearn.__version__}: é preciso >= 1.4 para o Random Forest aceitar NaN")

TRAIN_PATH = os.path.join("dados", "dataset_train_V4.csv")
TEST_PATH = os.path.join("dados", "dataset_test_V4.csv")
OUT_DIR, SUB_DIR = "outputs_modelos", "submissoes"
SUB_PATH = os.path.join(SUB_DIR, "2nd_sub.csv")
TARGET = "AGE_RANGE"
EXCLUIR = ["PID", "HHID", TARGET]
SEED = 42
AGE_LABELS = ["15-17", "18-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49",
              "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80-84", "85+"]
CONFIGS = {
    "A": {"max_features": "sqrt", "min_samples_leaf": 1},
    "B": {"max_features": "sqrt", "min_samples_leaf": 3},
    "C": {"max_features": 0.2, "min_samples_leaf": 3},
    "D": {"max_features": "sqrt", "min_samples_leaf": 3, "class_weight": "balanced_subsample"},
}

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SUB_DIR, exist_ok=True)
LOG_PATH = os.path.join(OUT_DIR, "2nd_sub.txt")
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
assert features == [c for c in test.columns if c not in EXCLUIR], "Treino e teste com features diferentes"
nominais = [c for c in features if not pd.api.types.is_numeric_dtype(train[c])]
numericas = [c for c in features if c not in nominais]

X, y = train[features].copy(), train[TARGET].astype(int).values
X_test = test[features].copy()
for d in (X, X_test):
    d[nominais] = d[nominais].astype(object).fillna("NaN")
log(f"scikit-learn {sklearn.__version__} | treino {X.shape} | teste {X_test.shape}")
log(f"Features: {len(numericas)} numéricas + {len(nominais)} nominais (one-hot)")


def pipeline(params):
    prep = ColumnTransformer([
        ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominais),
        ("num", "passthrough", numericas),
    ])
    rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, **params)
    return Pipeline([("prep", prep), ("rf", rf)])


# ---------------- validação cruzada (previsões out-of-fold guardadas para não re-treinar) ----------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(cv.split(X, y))
log("\nValidação cruzada (5 folds) - Macro F1:")
log(f"{'config':<6} {'F1 validação':>16} {'F1 treino':>10} | tempo")
resultados, oof = {}, {}
for nome, p in CONFIGS.items():
    t0, f1_val, f1_tr = time.time(), [], []
    oof[nome] = np.zeros(len(y), dtype=int)
    for tr, va in folds:
        m = pipeline(p).fit(X.iloc[tr], y[tr])
        oof[nome][va] = m.predict(X.iloc[va])
        f1_val.append(f1_score(y[va], oof[nome][va], average="macro"))
        f1_tr.append(f1_score(y[tr], m.predict(X.iloc[tr]), average="macro"))
    resultados[nome] = (np.mean(f1_val), np.std(f1_val), np.mean(f1_tr))
    log(f"{nome:<6} {np.mean(f1_val):.4f} ± {np.std(f1_val):.4f} {np.mean(f1_tr):>10.4f} | "
        f"{time.time() - t0:.0f}s   {p}")

melhor = max(resultados, key=lambda k: resultados[k][0])
f1m, f1s, f1t = resultados[melhor]
log(f"\nMelhor: {melhor} {CONFIGS[melhor]} -> Macro F1 validação {f1m:.4f} ± {f1s:.4f}")
log(f"Comparação com a 1st_sub (árvore de decisão, CV 0.4106): {f1m - 0.4106:+.4f}")
log("Nota: no Random Forest o F1 de treino é sempre muito alto (as árvores crescem até ao fim);"
    " o que conta é o F1 de validação.")

# ---------------- análise da melhor configuração ----------------
o = oof[melhor]
log("\nRelatório por classe (out-of-fold):")
log(classification_report(y, o, target_names=AGE_LABELS, digits=3, zero_division=0))
dist = np.abs(y - o)
log(f"Distância entre classe prevista e real: exata {np.mean(dist == 0) * 100:.1f}% | "
    f"até 1 classe {np.mean(dist <= 1) * 100:.1f}% | até 2 classes {np.mean(dist <= 2) * 100:.1f}%")

# ---------------- modelo final, importâncias e submissão ----------------
final = pipeline(CONFIGS[melhor]).fit(X, y)
nomes = final.named_steps["prep"].get_feature_names_out()
imp = pd.Series(final.named_steps["rf"].feature_importances_, index=nomes).sort_values(ascending=False)
log("\nTop 15 variáveis por importância (modelo final):")
log(imp.head(15).to_string(float_format=lambda v: f"{v:.4f}"))

prev = final.predict(X_test).astype(int)
sub = pd.DataFrame({"RowId": np.arange(len(X_test)), "AGE_RANGE": prev})
assert len(sub) == len(test) and sub["AGE_RANGE"].between(0, 15).all()
if len(sub) != 3655:
    log(f"ATENÇÃO: a submissão tem {len(sub)} linhas, mas o Kaggle espera 3655")
sub.to_csv(SUB_PATH, index=False)

esperado = pd.Series(y).value_counts(normalize=True).sort_index() * len(sub)
comp = pd.DataFrame({"previstas_teste": sub["AGE_RANGE"].value_counts().sort_index(),
                     "esperadas (proporção do treino)": esperado.round().astype(int)}).fillna(0).astype(int)
comp.index = [f"{i:>2} ({AGE_LABELS[i]})" for i in comp.index]
log(f"\nSubmissão guardada em {SUB_PATH} ({len(sub)} linhas)")
log("Distribuição das previsões no teste vs. esperado pelas proporções do treino:")
log(comp.to_string())