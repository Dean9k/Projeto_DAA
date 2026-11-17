"""
DAA 2026/2027 - Deteção de colunas numéricas guardadas como texto.

Para cada coluna lida como texto, separa os valores em:
  - número: só algarismos, com sinal e parte decimal opcionais (ex.: "70", "70.0", "1,5");
  - texto: tudo o resto (sem pressupor quais são os códigos especiais).
Uma coluna é candidata a numérica se tiver pelo menos um número.
O script lista TODOS os valores de texto encontrados em cada candidata, para decidirmos à mão.

Só lê os ficheiros originais: não altera nenhum dataset.
Uso (na raiz do projeto):  python detetar_numericas.py
Resultados em outputs_numericas/: relatorio_numericas.txt e colunas_numericas.csv
"""
import os
import re

import pandas as pd

TRAIN_PATH = os.path.join("dados", "dataset_train.csv")
TEST_PATH = os.path.join("dados", "dataset_test_X.csv")
OUT_DIR = "outputs_numericas"
os.makedirs(OUT_DIR, exist_ok=True)
LOG_PATH = os.path.join(OUT_DIR, "relatorio_numericas.txt")
open(LOG_PATH, "w", encoding="utf-8").close()

RE_NUM = re.compile(r"^-?\d+([.,]\d+)?$")


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(text + "\n")


def ler_csv(path):
    d = pd.read_csv(path, low_memory=False)
    return pd.read_csv(path, sep=";", low_memory=False) if d.shape[1] == 1 else d


def analisar(df):
    """Uma linha por coluna de texto que contém pelo menos um número."""
    linhas = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            continue
        v = s.dropna().astype(str).str.strip()
        e_num = v.str.match(RE_NUM)
        if e_num.sum() == 0:
            continue
        nums = pd.to_numeric(v[e_num].str.replace(",", "."), errors="coerce")
        texto = v[~e_num].value_counts()
        linhas.append({
            "coluna": c,
            "pct_numeros": round(e_num.mean() * 100, 1),     # % entre os valores não vazios
            "n_numeros": int(e_num.sum()),
            "n_texto": int((~e_num).sum()),
            "n_vazios_NaN": int(s.isna().sum()),
            "min": nums.min(),
            "max": nums.max(),
            "n_numeros_distintos": int(nums.nunique()),
            "n_textos_distintos": len(texto),
            "valores_texto": " | ".join(f"{k}:{n}" for k, n in texto.items()),
        })
    return pd.DataFrame(linhas).sort_values("pct_numeros", ascending=False)


train = ler_csv(TRAIN_PATH)
test = ler_csv(TEST_PATH) if os.path.exists(TEST_PATH) else None
log(f"Treino: {train.shape}  |  Teste: {test.shape if test is not None else 'não encontrado'}")

ja_num = [c for c in train.columns if pd.api.types.is_numeric_dtype(train[c])]
log(f"\nColunas já numéricas no ficheiro (não precisam de conversão) ({len(ja_num)}): {', '.join(ja_num)}")
res = analisar(train)
n_texto = sum(not pd.api.types.is_numeric_dtype(train[c]) for c in train.columns)
log(f"Colunas de texto: {n_texto}  |  das quais contêm pelo menos um número: {len(res)}")

# ---------- 1. Resumo global: que textos aparecem nas colunas candidatas? ----------
log("\n" + "=" * 90)
log("1. TODOS OS VALORES DE TEXTO ENCONTRADOS NAS COLUNAS COM NÚMEROS")
log("   (em quantas colunas aparece cada um e quantas vezes no total)")
log("=" * 90)
contagem = {}
for _, r in res.iterrows():
    if not r.valores_texto:
        continue
    for item in r.valores_texto.split(" | "):
        valor, n = item.rsplit(":", 1)
        cols, tot = contagem.get(valor, ([], 0))
        contagem[valor] = (cols + [r.coluna], tot + int(n))
for valor, (cols, tot) in sorted(contagem.items(), key=lambda x: (-len(x[1][0]), -x[1][1])):
    lista = ", ".join(cols) if len(cols) <= 12 else ", ".join(cols[:12]) + f", ... (+{len(cols) - 12})"
    log(f"   {valor!r}: {len(cols)} coluna(s), {tot} ocorrências  ->  {lista}")

# ---------- 2. Detalhe por coluna ----------
log("\n" + "=" * 90)
log("2. DETALHE POR COLUNA (ordenado pela % de valores que são números)")
log("=" * 90)
for _, r in res.iterrows():
    log(f"\n{r.coluna}: {r.pct_numeros}% números ({r.n_numeros}) | texto: {r.n_texto} | NaN: {r.n_vazios_NaN}")
    log(f"   números entre {r['min']:g} e {r['max']:g} ({r.n_numeros_distintos} valores distintos)")
    if r.valores_texto:
        log(f"   textos ({r.n_textos_distintos}): {r.valores_texto[:400]}{' ...' if len(r.valores_texto) > 400 else ''}")
    else:
        log("   sem texto: só números")

# ---------- 3. Comparação com o teste ----------
log("\n" + "=" * 90)
log("3. COMPARAÇÃO COM O TESTE")
log("=" * 90)
if test is None:
    log("Ficheiro de teste não encontrado.")
else:
    res_t = analisar(test).set_index("coluna")
    r_tr = res.set_index("coluna")
    log(f"Com números só no treino: {sorted(set(r_tr.index) - set(res_t.index)) or 'nenhuma'}")
    log(f"Com números só no teste: {sorted(set(res_t.index) - set(r_tr.index)) or 'nenhuma'}")

    def chaves(t):
        return {x.rsplit(":", 1)[0] for x in t.split(" | ")} if t else set()

    novos = False
    for c in sorted(set(r_tr.index) & set(res_t.index)):
        dif = chaves(res_t.loc[c, "valores_texto"]) - chaves(r_tr.loc[c, "valores_texto"])
        if dif:
            novos = True
            log(f"   {c}: texto que só aparece no teste -> {sorted(dif)}")
    if not novos:
        log("Nenhum valor de texto novo no teste.")

res.to_csv(os.path.join(OUT_DIR, "colunas_numericas.csv"), index=False)
log(f"\nTabela guardada em {os.path.join(OUT_DIR, 'colunas_numericas.csv')}. Nenhum dataset foi alterado.")
