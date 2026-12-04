"""
train.py - Treina a RedeLimpezaUrbana do zero.

Usa SO as particoes de treino e validacao. O conjunto de teste nao e lido aqui.

Decisoes (explicadas no README):
  - Perda: CrossEntropyLoss com pesos por classe (classes raras pesam mais) e
    label smoothing 0.05 (os rotulos tem algum ruido; evita a rede ficar
    "confiante demais").
  - Otimizador: AdamW (Adam com weight decay "desacoplado" = regularizacao L2 correta).
  - Taxa de aprendizado: cosine annealing (comeca em --lr e cai suavemente ate ~0).
  - Early stopping pelo F1-macro da VALIDACAO: guardamos os pesos da melhor epoca e
    paramos se passar --paciencia epocas sem melhorar. F1-macro e a media do F1 de
    cada classe, entao uma classe rara conta tanto quanto uma comum.

Saidas:
  models/modelo_treinado.pt       checkpoint com tudo que a inferencia precisa
  results/config_treino.json      configuracao, hardware, tempo e melhor epoca
  results/historico_treino.csv    loss/acuracia/F1 por epoca (treino x validacao)
  results/curvas_treino.png       graficos das curvas

Exemplos:
  python src/train.py                         # treino completo com os padroes
  python src/train.py --epocas 1 --max-lotes 20 --saida models/smoke.pt   # smoke test
"""

import argparse
import json
import platform
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from config import CLASSES, IMAGENS_PADRAO, MODELOS, RESULTADOS, SPLITS
from dataset import ImagensLimpezaUrbana, media_desvio, pesos_das_classes, transform_avaliacao, transform_treino
from model import RedeLimpezaUrbana, contar_parametros


def escolher_dispositivo() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")  # Mac com chip Apple
    return torch.device("cpu")


def fixar_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rodar_epoca(modelo, loader, perda_fn, disp, otimizador=None, max_lotes=None):
    """Uma passada pelos dados. Com otimizador = treino; sem = avaliacao."""
    treinando = otimizador is not None
    modelo.train(treinando)
    soma_perda, y_true, y_pred = 0.0, [], []
    with torch.set_grad_enabled(treinando):
        for k, (x, y) in enumerate(loader):
            if max_lotes and k >= max_lotes:
                break
            x, y = x.to(disp, non_blocking=True), y.to(disp, non_blocking=True)
            logits = modelo(x)
            perda = perda_fn(logits, y)
            if treinando:
                otimizador.zero_grad(set_to_none=True)
                perda.backward()
                otimizador.step()
            soma_perda += perda.item() * len(y)
            y_true += y.tolist()
            y_pred += logits.argmax(1).tolist()
    n = len(y_true)
    acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    f1 = f1_score(y_true, y_pred, average="macro", labels=list(range(len(CLASSES))), zero_division=0)
    return soma_perda / n, acc, f1


def plotar_curvas(hist: pd.DataFrame, destino: Path, melhor: int):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for i, (m, titulo) in enumerate([("perda", "Perda (CrossEntropy)"), ("acc", "Acuracia"),
                                     ("f1", "F1-macro")]):
        ax[i].plot(hist.epoca, hist[f"treino_{m}"], label="treino")
        ax[i].plot(hist.epoca, hist[f"val_{m}"], label="validacao")
        ax[i].axvline(melhor, color="gray", ls="--", lw=1, label=f"melhor epoca ({melhor})")
        ax[i].set_title(titulo)
        ax[i].set_xlabel("epoca")
        ax[i].grid(alpha=0.3)
        ax[i].legend()
    fig.tight_layout()
    fig.savefig(destino, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--imagens", type=Path, default=IMAGENS_PADRAO, help="pasta gerada pelo prepare_data.py")
    ap.add_argument("--splits", type=Path, default=SPLITS)
    ap.add_argument("--saida", type=Path, default=MODELOS / "modelo_treinado.pt")
    ap.add_argument("--resultados", type=Path, default=RESULTADOS)
    ap.add_argument("--tamanho", type=int, default=160, help="lado da imagem de entrada (px)")
    ap.add_argument("--epocas", type=int, default=60)
    ap.add_argument("--lote", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--paciencia", type=int, default=12, help="epocas sem melhora no F1 de validacao")
    ap.add_argument("--sem-augmentation", action="store_true")
    ap.add_argument("--sem-residual", action="store_true")
    ap.add_argument("--sem-pesos-classe", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-lotes", type=int, default=None, help="limita lotes por epoca (smoke test)")
    ap.add_argument("--nome", default="principal", help="nome do experimento (prefixo dos arquivos de resultado)")
    args = ap.parse_args()

    fixar_seed(args.seed)
    disp = escolher_dispositivo()
    args.resultados.mkdir(parents=True, exist_ok=True)
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    print(f"Dispositivo: {disp}" + (f" ({torch.cuda.get_device_name(0)})" if disp.type == "cuda" else ""))

    # Normalizacao com estatisticas do TREINO apenas.
    media, desvio = media_desvio(args.splits / "train.csv", args.imagens)
    print("media RGB:", np.round(media, 4), "desvio RGB:", np.round(desvio, 4))

    ds_treino = ImagensLimpezaUrbana(args.splits / "train.csv", args.imagens,
                                     transform_treino(args.tamanho, media, desvio, not args.sem_augmentation))
    ds_val = ImagensLimpezaUrbana(args.splits / "val.csv", args.imagens,
                                  transform_avaliacao(args.tamanho, media, desvio))
    g = torch.Generator().manual_seed(args.seed)
    # No Windows cada worker e um processo novo que carrega o PyTorch inteiro (muita memoria virtual).
    # A validacao (sem augmentation) precisa de bem menos: 1 worker basta.
    pin = disp.type == "cuda"
    w_val = min(args.workers, 1)
    dl_treino = DataLoader(ds_treino, batch_size=args.lote, shuffle=True, generator=g, drop_last=True,
                           num_workers=args.workers, pin_memory=pin, persistent_workers=args.workers > 0)
    dl_val = DataLoader(ds_val, batch_size=args.lote * 2, shuffle=False,
                        num_workers=w_val, pin_memory=pin, persistent_workers=w_val > 0)
    print(f"treino: {len(ds_treino)} imagens | validacao: {len(ds_val)} imagens")

    modelo = RedeLimpezaUrbana(len(CLASSES), dropout=args.dropout, residual=not args.sem_residual).to(disp)
    n_param = contar_parametros(modelo)
    print(f"parametros treinaveis: {n_param:,}".replace(",", "."))

    pesos = None if args.sem_pesos_classe else pesos_das_classes(ds_treino.rotulos).to(disp)
    if pesos is not None:
        print("pesos das classes:", {c: round(float(p), 2) for c, p in zip(CLASSES, pesos)})
    perda_fn = nn.CrossEntropyLoss(weight=pesos, label_smoothing=args.label_smoothing)
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    agendador = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, T_max=args.epocas, eta_min=args.lr * 0.01)

    historico, melhor_f1, melhor_epoca, sem_melhora = [], -1.0, 0, 0
    inicio = time.time()
    for epoca in range(1, args.epocas + 1):
        t0 = time.time()
        tr = rodar_epoca(modelo, dl_treino, perda_fn, disp, otimizador, args.max_lotes)
        va = rodar_epoca(modelo, dl_val, perda_fn, disp, None, args.max_lotes)
        lr_atual = otimizador.param_groups[0]["lr"]
        agendador.step()
        historico.append(dict(epoca=epoca, lr=lr_atual,
                              treino_perda=tr[0], treino_acc=tr[1], treino_f1=tr[2],
                              val_perda=va[0], val_acc=va[1], val_f1=va[2]))
        marca = ""
        if va[2] > melhor_f1:
            melhor_f1, melhor_epoca, sem_melhora, marca = va[2], epoca, 0, "  <- melhor"
            torch.save(dict(
                pesos=modelo.state_dict(),
                arquitetura=modelo.config,
                classes=CLASSES,
                tamanho=args.tamanho,
                media=media,
                desvio=desvio,
                epoca=epoca,
                val_f1_macro=va[2],
                val_acc=va[1],
                seed=args.seed,
            ), args.saida)
        else:
            sem_melhora += 1
        print(f"epoca {epoca:3d} | lr {lr_atual:.2e} | treino perda {tr[0]:.3f} acc {tr[1]:.3f} f1 {tr[2]:.3f}"
              f" | val perda {va[0]:.3f} acc {va[1]:.3f} f1 {va[2]:.3f} | {time.time() - t0:.0f}s{marca}",
              flush=True)
        # Grava o historico a cada epoca: se o treino for interrompido, o registro nao se perde.
        pd.DataFrame(historico).to_csv(
            args.resultados / f"{'' if args.nome == 'principal' else args.nome + '_'}historico_treino.csv",
            index=False)
        if sem_melhora >= args.paciencia:
            print(f"Early stopping: {args.paciencia} epocas sem melhorar o F1 de validacao.")
            break

    duracao = time.time() - inicio
    hist = pd.DataFrame(historico)
    pref = "" if args.nome == "principal" else f"{args.nome}_"
    hist.to_csv(args.resultados / f"{pref}historico_treino.csv", index=False)
    plotar_curvas(hist, args.resultados / f"{pref}curvas_treino.png", melhor_epoca)
    config = dict(
        experimento=args.nome,
        argumentos={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        dispositivo=str(disp),
        gpu=torch.cuda.get_device_name(0) if disp.type == "cuda" else None,
        cpu=platform.processor(),
        sistema=platform.platform(),
        torch=torch.__version__,
        parametros_treinaveis=n_param,
        imagens_treino=len(ds_treino),
        imagens_validacao=len(ds_val),
        media_rgb=media,
        desvio_rgb=desvio,
        pesos_classe=None if pesos is None else [round(float(p), 4) for p in pesos],
        epocas_executadas=len(hist),
        melhor_epoca=melhor_epoca,
        melhor_val_f1_macro=melhor_f1,
        val_acc_na_melhor_epoca=float(hist.loc[hist.epoca == melhor_epoca, "val_acc"].iloc[0]),
        tempo_treino_min=round(duracao / 60, 1),
        modelo_salvo=str(args.saida),
    )
    (args.resultados / f"{pref}config_treino.json").write_text(json.dumps(config, indent=2, ensure_ascii=False),
                                                              encoding="utf-8")
    print(f"Fim: melhor F1-macro de validacao {melhor_f1:.3f} na epoca {melhor_epoca}; "
          f"{duracao / 60:.1f} min. Modelo em {args.saida}")


if __name__ == "__main__":
    main()
