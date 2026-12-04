"""
dataset.py - Leitura das imagens preparadas e transformacoes (pre-processamento).

Pre-processamento:
  - Normalizacao por canal (R, G, B) com media e desvio calculados SO no treino
    (calcular no conjunto todo vazaria informacao da validacao/teste).
  - Treino: data augmentation para a rede nao decorar as fotos:
      recorte aleatorio (RandomResizedCrop), espelhamento horizontal,
      rotacao pequena, variacao leve de brilho/contraste/saturacao e, as vezes,
      borrao ou perda de resolucao (para a nitidez da foto nao virar pista da classe).
  - Validacao/teste/inferencia: so redimensiona e normaliza (nada aleatorio).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from config import CLASSES


class ImagensLimpezaUrbana(Dataset):
    """Le um CSV de particao (data/splits/<particao>.csv) e devolve (imagem, indice_da_classe)."""

    def __init__(self, csv: Path, raiz_imagens: Path, transform=None):
        self.df = pd.read_csv(csv)
        self.raiz = Path(raiz_imagens)
        self.transform = transform
        self.rotulos = [CLASSES.index(c) for c in self.df.classe]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = Image.open(self.raiz / self.df.arquivo.iloc[i]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.rotulos[i]


def media_desvio(csv: Path, raiz_imagens: Path, tamanho: int = 64):
    """Media e desvio por canal das imagens de TREINO (em [0, 1]).

    Usa as imagens reduzidas para `tamanho` px so para ser rapido; a estatistica
    por canal praticamente nao muda com a resolucao.
    """
    df = pd.read_csv(csv)
    soma = np.zeros(3)
    soma_q = np.zeros(3)
    n = 0
    for a in df.arquivo:
        x = np.asarray(Image.open(Path(raiz_imagens) / a).convert("RGB").resize((tamanho, tamanho)),
                       dtype=np.float64) / 255.0
        x = x.reshape(-1, 3)
        soma += x.sum(0)
        soma_q += (x ** 2).sum(0)
        n += x.shape[0]
    media = soma / n
    desvio = np.sqrt(soma_q / n - media ** 2)
    return media.tolist(), desvio.tolist()


def transform_treino(tamanho: int, media, desvio, aumentar: bool = True):
    if not aumentar:  # usado no experimento "sem augmentation"
        return transform_avaliacao(tamanho, media, desvio)
    return T.Compose([
        T.RandomResizedCrop(tamanho, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        # Cada fonte tem uma "qualidade" de imagem (video borrado, Street View, celular
        # nitido). Borrar ou baixar a resolucao ao acaso tira da rede essa pista falsa.
        T.RandomApply([T.GaussianBlur(5, sigma=(0.3, 1.5))], p=0.25),
        T.RandomApply([T.Resize(tamanho // 2), T.Resize((tamanho, tamanho))], p=0.25),
        T.ToTensor(),
        T.Normalize(media, desvio),
    ])


def transform_avaliacao(tamanho: int, media, desvio):
    return T.Compose([
        T.Resize((tamanho, tamanho)),
        T.ToTensor(),
        T.Normalize(media, desvio),
    ])


def pesos_das_classes(rotulos, n_classes: int = len(CLASSES)) -> torch.Tensor:
    """Peso de cada classe na perda = inverso da frequencia no treino (normalizado p/ media 1).

    Assim uma classe com poucas imagens (ex.: restos_de_poda) pesa mais por exemplo,
    e a rede nao "desiste" dela so porque ela aparece pouco.
    """
    contagem = np.bincount(rotulos, minlength=n_classes).astype(np.float64)
    presentes = contagem > 0
    pesos = np.zeros(n_classes)
    pesos[presentes] = contagem.sum() / (presentes.sum() * contagem[presentes])
    pesos[presentes] /= pesos[presentes].mean()  # classe ausente fica com peso 0
    return torch.tensor(pesos, dtype=torch.float32)
