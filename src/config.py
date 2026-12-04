"""Constantes compartilhadas entre os scripts (classes e caminhos padrao)."""

from pathlib import Path

# A ordem importa: o indice de cada classe e o neuronio de saida correspondente da rede.
CLASSES = [
    "sem_problema",
    "lixo_acumulado",
    "entulho",
    "volumosos",
    "restos_de_poda",
    "lixeira_transbordando",
]

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
SPLITS = RAIZ_PROJETO / "data" / "splits"
MODELOS = RAIZ_PROJETO / "models"
RESULTADOS = RAIZ_PROJETO / "results"
CONHECIMENTO = RAIZ_PROJETO / "knowledge" / "regras.json"

# Imagens preparadas ficam FORA do projeto (sao grandes e sao regeneraveis pelo prepare_data.py).
IMAGENS_PADRAO = Path("C:/ia/data/processed")
