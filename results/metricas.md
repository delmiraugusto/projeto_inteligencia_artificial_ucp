# Metricas no conjunto de teste

- Imagens de teste: **2049**
- Acuracia: **69.6%**
- F1-macro: **0.674** (media simples do F1 das 6 classes)
- F1 ponderado: 0.697

| classe | precisao | recall | F1 | n |
|---|---|---|---|---|
| sem_problema | 0.813 | 0.709 | 0.757 | 742 |
| lixo_acumulado | 0.502 | 0.388 | 0.438 | 263 |
| entulho | 0.803 | 0.682 | 0.737 | 418 |
| volumosos | 0.568 | 0.801 | 0.665 | 297 |
| restos_de_poda | 0.484 | 0.824 | 0.610 | 131 |
| lixeira_transbordando | 0.827 | 0.843 | 0.835 | 198 |

## Por fonte de dados

| fonte | n | acuracia | F1-macro (classes presentes) |
|---|---|---|---|
| gigo | 677 | 57.8% | 0.467 |
| montevideo | 452 | 87.4% | 0.875 |
| rsu | 920 | 69.6% | 0.682 |

## Limiar de confianca (0.6)

- Iriam para revisao humana: 26.5% das imagens
- Acuracia das aceitas automaticamente: 79.3%
- Acuracia das enviadas para revisao: 42.6%
