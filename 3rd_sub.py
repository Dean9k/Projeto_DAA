"""
DAA 2026/2027 - 3.ª SUBMISSÃO (3rd_sub): Gradient Boosting (HistGradientBoostingClassifier)

Data: novembro de 2026  |  Dados: V4 (dados/dataset_train_V4.csv, dados/dataset_test_V4.csv)
Resultado Kaggle (Macro F1 público): ________   |   Macro F1 validação cruzada: ________

PORQUÊ ESTE MODELO
  - Gradient Boosting do próprio scikit-learn: não é preciso instalar nada.
  - Cada árvore corrige os erros das anteriores (ao contrário do Random Forest, onde são independentes).
  - Trata NaN e variáveis nominais de forma nativa (sem one-hot).

FEATURES (iguais à 1st_sub e 2nd_sub, para a comparação ser justa)
  - Todas as colunas da V4 exceto PID, HHID e AGE_RANGE (alvo).
  - Numéricas: usadas diretamente, com NaN.
  - 22 nominais: categorias nativas do modelo (sem one-hot); categorias que só existem
    no teste passam a NaN.

MODELO E HIPERPARÂMETROS
  - HistGradientBoostingClassifier(max_iter=500, early_stopping=True, validation_fraction=0.1,
    n_iter_no_change=20, random_state=42): o número de árvores é decidido automaticamente,
    parando quando o modelo deixa de melhorar numa parte do treino reservada (evita sobreajustamento).
  - Apenas 4 configurações (script leve):
        A: learning_rate=0.10, max_leaf_nodes=31, min_samples_leaf=20
        B: learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0
        C: learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, max_features=0.5
        D: igual a B + class_weight="balanced"
  - Escolhida a configuração com maior Macro F1 médio na validação cruzada.

VALIDAÇÃO
  - StratifiedKFold(n_splits=5, shuffle=True, random_state=42), métrica Macro F1 (iguais às anteriores).
  - 1st_sub (árvore de decisão):  CV 0.4106 | Kaggle 0.37
  - 2nd_sub (Random Forest, C):   CV 0.4565 | Kaggle 0.44

SAÍDAS
  - outputs_modelos/3rd_sub.txt          (relatório)
  - submissoes/3rd_sub.csv               (RowId, AGE_RANGE; pela ordem das linhas do teste)

Uso (na raiz do projeto):  python 3rd_sub.py
Não altera nenhum ficheiro de dados.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold

if tuple(int(x) for x in sklearn.__version__.split(".")[:2]) < (1, 4):
    sys.exit(f"scikit-learn {sklearn.__version__}: é preciso >= 1.4")

TRAIN_PATH = os.path.join("dados", "dataset_train_V4.csv")
TEST_PATH = os.path.join("dados", "dataset_test_V4.csv")
OUT_DIR, SUB_DIR = "outputs_modelos", "submissoes"
SUB_PATH = os.path.join(SUB_DIR, "3rd_sub.csv")
TARGET = "AGE_RANGE"
EXCLUIR = ["PID", "HHID", TARGET]
SEED = 42
AGE_LABELS = ["15-17", "18-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49",
              "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80-84", "85+"]
BASE = {"max_iter": 500, "early_stopping": True, "validation_fraction": 0.1, "n_iter_no_change": 20,
        "categorical_features": "from_dtype", "random_state": SEED}
CONFIGS = {
    "A": {"learning_rate": 0.10, "max_leaf_nodes": 31, "min_samples_leaf": 20},
    "B": {"learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 1.0},
    "C": {"learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 40, "l2_regularization": 1.0,
          "max_features": 0.5},
    "D": {"learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 1.0,
          "class_weight": "balanced"},
}

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SUB_DIR, exist_ok=True)
LOG_PATH = os.path.join(OUT_DIR, "3rd_sub.txt")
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

X, y = train[features].copy(), train[TARGET].astype(int).values
X_test = test[features].copy()
for c in nominais:                                   # categorias definidas pelo treino
    cats = sorted(X[c].dropna().astype(str).unique())
    X[c] = pd.Categorical(X[c].astype(object).where(X[c].notna()), categories=cats)
    novos = X_test[c].notna() & ~X_test[c].astype(str).isin(cats)       # categorias só do teste -> NaN
    X_test[c] = pd.Categorical(X_test[c].astype(object).where(X_test[c].notna() & ~novos), categories=cats)
log(f"scikit-learn {sklearn.__version__} | treino {X.shape} | teste {X_test.shape}")
log(f"Features: {len(features) - len(nominais)} numéricas + {len(nominais)} nominais (categorias nativas)")

# ---------------- validação cruzada ----------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(cv.split(X, y))
log("\nValidação cruzada (5 folds) - Macro F1:")
log(f"{'config':<6} {'F1 validação':>16} {'F1 treino':>10} {'nº árvores':>11} | tempo")
resultados, oof = {}, {}
for nome, p in CONFIGS.items():
    t0, f1_val, f1_tr, n_it = time.time(), [], [], []
    oof[nome] = np.zeros(len(y), dtype=int)
    for tr, va in folds:
        m = HistGradientBoostingClassifier(**BASE, **p).fit(X.iloc[tr], y[tr])
        oof[nome][va] = m.predict(X.iloc[va])
        f1_val.append(f1_score(y[va], oof[nome][va], average="macro"))
        f1_tr.append(f1_score(y[tr], m.predict(X.iloc[tr]), average="macro"))
        n_it.append(m.n_iter_)
    resultados[nome] = (np.mean(f1_val), np.std(f1_val), np.mean(f1_tr))
    log(f"{nome:<6} {np.mean(f1_val):.4f} ± {np.std(f1_val):.4f} {np.mean(f1_tr):>10.4f} {np.mean(n_it):>11.0f} | "
        f"{time.time() - t0:.0f}s")

melhor = max(resultados, key=lambda k: resultados[k][0])
f1m, f1s, f1t = resultados[melhor]
log(f"\nMelhor: {melhor} {CONFIGS[melhor]} -> Macro F1 validação {f1m:.4f} ± {f1s:.4f} (treino {f1t:.4f})")
log(f"Comparação: árvore 0.4106 ({f1m - 0.4106:+.4f}) | Random Forest 0.4565 ({f1m - 0.4565:+.4f})")

# ---------------- análise da melhor configuração ----------------
o = oof[melhor]
log("\nRelatório por classe (out-of-fold):")
log(classification_report(y, o, target_names=AGE_LABELS, digits=3, zero_division=0))
dist = np.abs(y - o)
log(f"Distância entre classe prevista e real: exata {np.mean(dist == 0) * 100:.1f}% | "
    f"até 1 classe {np.mean(dist <= 1) * 100:.1f}% | até 2 classes {np.mean(dist <= 2) * 100:.1f}%")

# ---------------- modelo final e submissão ----------------
final = HistGradientBoostingClassifier(**BASE, **CONFIGS[melhor]).fit(X, y)
log(f"\nModelo final treinado com todo o treino: {final.n_iter_} árvores por classe (paragem automática)")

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