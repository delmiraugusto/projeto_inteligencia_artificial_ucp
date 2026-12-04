# Metricas no conjunto de teste

- Imagens de teste: **1504**
- Acuracia: **71.9%**
- F1-macro: **0.727** (media simples do F1 das 6 classes)
- F1 ponderado: 0.714

| classe | precisao | recall | F1 | n |
|---|---|---|---|---|
| sem_problema | 0.754 | 0.710 | 0.731 | 441 |
| lixo_acumulado | 0.642 | 0.447 | 0.527 | 273 |
| entulho | 0.836 | 0.731 | 0.780 | 216 |
| volumosos | 0.621 | 0.803 | 0.700 | 304 |
| restos_de_poda | 0.636 | 0.926 | 0.754 | 68 |
| lixeira_transbordando | 0.835 | 0.901 | 0.867 | 202 |

## Por fonte de dados

| fonte | n | acuracia | F1-macro (classes presentes) |
|---|---|---|---|
| gigo | 710 | 63.8% | 0.498 |
| montevideo | 331 | 84.3% | 0.833 |
| rsu | 463 | 75.6% | 0.716 |

## Limiar de confianca (0.6)

- Iriam para revisao humana: 32.0% das imagens
- Acuracia das aceitas automaticamente: 83.0%
- Acuracia das enviadas para revisao: 48.5%
