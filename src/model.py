"""
model.py - Definicao da rede neural (CNN propria, sem nenhum peso pre-treinado).

Arquitetura (entrada padrao 3 x 160 x 160, ou seja, imagem RGB 160x160 normalizada):

  Entrada  3 x 160 x 160
  Haste    Conv 3x3 (3->32) -> BatchNorm -> ReLU                      32 x 160 x 160
  Bloco 1  [Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN] + atalho -> ReLU -> MaxPool 2x2   32 x 80 x 80
  Bloco 2  idem, 32 -> 64 canais                                       64 x 40 x 40
  Bloco 3  idem, 64 -> 128                                            128 x 20 x 20
  Bloco 4  idem, 128 -> 256                                           256 x 10 x 10
  Bloco 5  idem, 256 -> 256                                           256 x 5 x 5
  Cabeca   Global Average Pooling -> Dropout(0.3) -> Linear(256 -> 6)    6 (logits)

- "atalho" (conexao residual, escrita por nos): soma a entrada do bloco a saida das
  duas convolucoes. Quando o numero de canais muda, o atalho passa por uma Conv 1x1.
  Isso facilita o fluxo do gradiente e deixa o treino mais estavel. O parametro
  `residual=False` remove os atalhos (usado no experimento comparativo).
- Ativacao: ReLU. A saida sao 6 "logits"; o softmax e aplicado na perda
  (CrossEntropyLoss) e na inferencia, para virar probabilidade.
- Os pesos comecam aleatorios (inicializacao de He/Kaiming, adequada para ReLU);
  nada e baixado nem importado de modelos prontos.
"""

import torch
import torch.nn as nn


class BlocoConv(nn.Module):
    def __init__(self, entrada: int, saida: int, residual: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(entrada, saida, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(saida)
        self.conv2 = nn.Conv2d(saida, saida, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(saida)
        self.relu = nn.ReLU(inplace=True)
        self.residual = residual
        # Atalho: identidade se os canais nao mudam; senao, Conv 1x1 para ajustar.
        if not residual:
            self.atalho = None
        elif entrada == saida:
            self.atalho = nn.Identity()
        else:
            self.atalho = nn.Sequential(nn.Conv2d(entrada, saida, 1, bias=False), nn.BatchNorm2d(saida))
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        if self.residual:
            y = y + self.atalho(x)
        return self.pool(self.relu(y))


class RedeLimpezaUrbana(nn.Module):
    def __init__(self, n_classes: int = 6, canais=(32, 64, 128, 256, 256),
                 dropout: float = 0.3, residual: bool = True):
        super().__init__()
        self.config = dict(n_classes=n_classes, canais=list(canais), dropout=dropout, residual=residual)
        self.haste = nn.Sequential(
            nn.Conv2d(3, canais[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(canais[0]),
            nn.ReLU(inplace=True),
        )
        blocos, c_ant = [], canais[0]
        for c in canais:
            blocos.append(BlocoConv(c_ant, c, residual))
            c_ant = c
        self.blocos = nn.Sequential(*blocos)
        self.cabeca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # media de cada mapa -> vetor de 256 (independe do tamanho da entrada)
            nn.Flatten(),
            nn.Dropout(dropout),      # desliga 30% dos neuronios no treino: combate overfitting
            nn.Linear(c_ant, n_classes),
        )
        self._inicializar()

    def _inicializar(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.cabeca(self.blocos(self.haste(x)))


def contar_parametros(modelo: nn.Module) -> int:
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


if __name__ == "__main__":
    # python src/model.py -> imprime o resumo da arquitetura e o formato de cada etapa
    m = RedeLimpezaUrbana()
    x = torch.zeros(1, 3, 160, 160)
    print(f"Entrada: {tuple(x.shape)}")
    x = m.haste(x)
    print(f"Haste:   {tuple(x.shape)}")
    for i, b in enumerate(m.blocos, 1):
        x = b(x)
        print(f"Bloco {i}: {tuple(x.shape)}")
    print(f"Saida:   {tuple(m.cabeca(x).shape)}")
    print(f"Parametros treinaveis: {contar_parametros(m):,}".replace(",", "."))
    print(f"Sem residual: {contar_parametros(RedeLimpezaUrbana(residual=False)):,}".replace(",", "."))
