"""
DAA 2026/2027 - Verificação dos tipos de dados da V4 (treino e teste).
Só lê os ficheiros. Uso (na raiz do projeto):  python verificar_tipos_V4.py
"""
import os

import pandas as pd

train = pd.read_csv(os.path.join("dados", "dataset_train_V4.csv"), low_memory=False)
test = pd.read_csv(os.path.join("dados", "dataset_test_V4.csv"), low_memory=False)

for nome, df in [("TREINO", train), ("TESTE", test)]:
    print(f"\n===== {nome}: {df.shape[0]} linhas x {df.shape[1]} colunas =====")
    tipos = df.dtypes.astype(str)
    print(tipos.value_counts().to_string())
    for t in sorted(tipos.unique()):
        cols = tipos[tipos == t].index.tolist()
        print(f"\n[{t}] ({len(cols)}): {', '.join(cols)}")

# Coerência entre treino e teste (ignorando o alvo)
comuns = [c for c in train.columns if c in test.columns]
dif = {c: (str(train[c].dtype), str(test[c].dtype)) for c in comuns if train[c].dtype != test[c].dtype}
print("\n===== COMPARAÇÃO TREINO vs TESTE =====")
print(f"Colunas só no treino: {[c for c in train.columns if c not in test.columns]}")
print(f"Colunas só no teste:  {[c for c in test.columns if c not in train.columns]}")
print(f"Colunas com tipo diferente: {dif if dif else 'nenhuma'}")
