"""
evaluate.py - Avalia o modelo salvo usando APENAS o conjunto de teste.

O teste nunca foi visto no treino nem usado para escolher hiperparametros
(essas escolhas foram feitas na validacao). Este script so carrega o modelo e mede.

Gera em results/:
  metricas.md                   acuracia, precisao/recall/F1 por classe, F1-macro,
                                resultado por fonte de dados e analise do limiar de confianca
  matriz_confusao.png           contagens e porcentagem por linha (classe verdadeira)
  acertos.png / erros.png       exemplos do teste: verdadeiro x previsto x confianca

Uso:
  python src/evaluate.py --modelo models/modelo_treinado.pt
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from config import IMAGENS_PADRAO, MODELOS, RESULTADOS, SPLITS
from dataset import ImagensLimpezaUrbana, transform_avaliacao
from model import RedeLimpezaUrbana
from train import escolher_dispositivo

LIMIAR_PADRAO = 0.6  # abaixo disso a inferencia recomenda revisao humana


def carregar_modelo(caminho: Path, disp):
    ck = torch.load(caminho, map_location=disp, weights_only=False)
    modelo = RedeLimpezaUrbana(**ck["arquitetura"]).to(disp)
    modelo.load_state_dict(ck["pesos"])
    modelo.eval()
    return modelo, ck


@torch.no_grad()
def prever(modelo, loader, disp):
    probs = []
    for x, _ in loader:
        probs.append(torch.softmax(modelo(x.to(disp)), dim=1).cpu())
    return torch.cat(probs).numpy()


def matriz_confusao(y, p, classes, destino: Path):
    cm = confusion_matrix(y, p, labels=range(len(classes)))
    cm_pct = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{100 * cm_pct[i, j]:.0f}%", ha="center", va="center",
                    color="white" if cm_pct[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("classe prevista")
    ax.set_ylabel("classe verdadeira")
    ax.set_title("Matriz de confusao - conjunto de teste")
    fig.tight_layout()
    fig.savefig(destino, dpi=130)
    plt.close(fig)
    return cm


def grade_exemplos(df: pd.DataFrame, raiz: Path, titulo: str, destino: Path, n: int = 18):
    df = df.head(n)
    cols = 6
    linhas = max(1, int(np.ceil(len(df) / cols)))
    fig, axs = plt.subplots(linhas, cols, figsize=(cols * 2.6, linhas * 3.0))
    for ax in np.atleast_1d(axs).ravel():
        ax.axis("off")
    for ax, r in zip(np.atleast_1d(axs).ravel(), df.itertuples()):
        ax.imshow(Image.open(raiz / r.arquivo).convert("RGB"))
        cor = "green" if r.classe == r.prevista else "red"
        ax.set_title(f"V: {r.classe}\nP: {r.prevista} ({100 * r.confianca:.0f}%)", fontsize=8, color=cor)
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(destino, dpi=110)
    plt.close(fig)


def amostra_por_classe(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Pega exemplos variados: um pouco de cada classe verdadeira (round-robin)."""
    grupos = [g.sample(frac=1, random_state=seed) for _, g in df.groupby("classe")]
    saida, i = [], 0
    while len(saida) < n and any(i < len(g) for g in grupos):
        for g in grupos:
            if i < len(g) and len(saida) < n:
                saida.append(g.iloc[i])
        i += 1
    return pd.DataFrame(saida)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", "--model", type=Path, default=MODELOS / "modelo_treinado.pt")
    ap.add_argument("--imagens", type=Path, default=IMAGENS_PADRAO)
    ap.add_argument("--splits", type=Path, default=SPLITS)
    ap.add_argument("--resultados", type=Path, default=RESULTADOS)
    ap.add_argument("--limiar", type=float, default=LIMIAR_PADRAO)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    disp = escolher_dispositivo()
    modelo, ck = carregar_modelo(args.modelo, disp)
    classes = ck["classes"]
    args.resultados.mkdir(parents=True, exist_ok=True)

    ds = ImagensLimpezaUrbana(args.splits / "test.csv", args.imagens,
                              transform_avaliacao(ck["tamanho"], ck["media"], ck["desvio"]))
    probs = prever(modelo, DataLoader(ds, batch_size=128, num_workers=2), disp)
    y = np.array(ds.rotulos)
    p = probs.argmax(1)
    conf = probs.max(1)

    df = ds.df.copy()
    df["prevista"] = [classes[i] for i in p]
    df["confianca"] = conf
    for i, c in enumerate(classes):
        df[f"prob_{c}"] = probs[:, i]

    rel = classification_report(y, p, labels=range(len(classes)), target_names=classes,
                                output_dict=True, zero_division=0)
    cm = matriz_confusao(y, p, classes, args.resultados / "matriz_confusao.png")

    # Resultado por fonte: mostra se a rede vai bem em todas as origens de imagem
    # (ruas brasileiras, Amsterda, Montevideu) ou so em algumas.
    por_fonte = {}
    for fonte, g in df.groupby("fonte"):
        yy = [classes.index(c) for c in g.classe]
        pp = [classes.index(c) for c in g.prevista]
        por_fonte[fonte] = dict(n=len(g), acuracia=accuracy_score(yy, pp),
                                f1_macro_classes_presentes=f1_score(yy, pp, average="macro",
                                                                    labels=sorted(set(yy)), zero_division=0))

    # Limiar de confianca: se so aceitarmos automaticamente previsoes com confianca
    # >= limiar, quantas imagens iriam para revisao humana e qual a acuracia do resto?
    aceitas = conf >= args.limiar
    limiar = dict(limiar=args.limiar,
                  fracao_para_revisao_humana=float(1 - aceitas.mean()),
                  acuracia_das_aceitas=float((p[aceitas] == y[aceitas]).mean()) if aceitas.any() else None,
                  acuracia_das_enviadas_para_revisao=float((p[~aceitas] == y[~aceitas]).mean())
                  if (~aceitas).any() else None)

    metricas = dict(
        modelo=str(args.modelo),
        epoca_do_modelo=ck["epoca"],
        n_teste=int(len(y)),
        acuracia=float(accuracy_score(y, p)),
        f1_macro=float(rel["macro avg"]["f1-score"]),
        f1_ponderado=float(rel["weighted avg"]["f1-score"]),
        por_classe={c: {k: float(v) for k, v in rel[c].items()} for c in classes},
        por_fonte=por_fonte,
        limiar_confianca=limiar,
        matriz_confusao=cm.tolist(),
    )

    linhas = ["# Metricas no conjunto de teste", "",
              f"- Imagens de teste: **{len(y)}**",
              f"- Acuracia: **{100 * metricas['acuracia']:.1f}%**",
              f"- F1-macro: **{metricas['f1_macro']:.3f}** (media simples do F1 das 6 classes)",
              f"- F1 ponderado: {metricas['f1_ponderado']:.3f}", "",
              "| classe | precisao | recall | F1 | n |", "|---|---|---|---|---|"]
    for c in classes:
        r = rel[c]
        linhas.append(f"| {c} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1-score']:.3f} | {int(r['support'])} |")
    linhas += ["", "## Por fonte de dados", "", "| fonte | n | acuracia | F1-macro (classes presentes) |",
               "|---|---|---|---|"]
    for f, v in por_fonte.items():
        linhas.append(f"| {f} | {v['n']} | {100 * v['acuracia']:.1f}% | {v['f1_macro_classes_presentes']:.3f} |")
    linhas += ["", f"## Limiar de confianca ({args.limiar})", "",
               f"- Iriam para revisao humana: {100 * limiar['fracao_para_revisao_humana']:.1f}% das imagens",
               f"- Acuracia das aceitas automaticamente: "
               f"{100 * (limiar['acuracia_das_aceitas'] or 0):.1f}%",
               f"- Acuracia das enviadas para revisao: "
               f"{100 * (limiar['acuracia_das_enviadas_para_revisao'] or 0):.1f}%"]
    (args.resultados / "metricas.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")

    acertos = df[df.classe == df.prevista]
    erros = df[df.classe != df.prevista].sort_values("confianca", ascending=False)
    grade_exemplos(amostra_por_classe(acertos, 18, args.seed), args.imagens,
                   "Acertos no teste (V = verdadeira, P = prevista)", args.resultados / "acertos.png")
    grade_exemplos(amostra_por_classe(erros, 18, args.seed), args.imagens,
                   "Erros no teste (V = verdadeira, P = prevista)", args.resultados / "erros.png")

    print("\n".join(linhas))


if __name__ == "__main__":
    main()
