# Classificação de problemas de limpeza urbana em fotos de rua com uma CNN treinada do zero

## Identificação

- **Integrantes:**
  - Delmir Augusto Gorges Silva
  - Jonnifer dos Santos Januário Pereira
  - Felipe da Silva Simões
- **Disciplina:** Inteligência Artificial
- **Instituição:** UCP - Universidade Católica de Petrópolis

## 1. Objetivo

A prefeitura recebe fotos enviadas por cidadãos reclamando de problemas de limpeza urbana. Fizemos uma rede neural convolucional (CNN), criada e treinada do zero por nós, que olha uma foto de rua e diz qual problema aparece nela, para ajudar a separar essas reclamações.

- **Entrada:** uma foto (JPG, PNG, BMP ou WEBP, de qualquer tamanho). A rede recebe a foto redimensionada para 160×160.
- **Saída da rede:** a probabilidade de cada uma das 6 classes.

| classe | o que é |
|---|---|
| `sem_problema` | rua, calçada ou contêiner sem lixo |
| `lixo_acumulado` | sacos de lixo, papelão, lixo doméstico na rua |
| `entulho` | restos de obra (tijolo, concreto, areia, madeira) |
| `volumosos` | móveis, colchões, eletrodomésticos abandonados |
| `restos_de_poda` | galhos e folhagem |
| `lixeira_transbordando` | contêiner cheio ou com lixo em volta |

O programa de inferência (`predict.py`) mostra:
- a classe prevista, a confiança e o top-3;
- um aviso de **revisão humana** quando a confiança é menor que 0,6;
- para a classe prevista, quem é o responsável (em Petrópolis, a Comdep), se provavelmente é infração, a lei e a multa.

A parte legal **não é aprendida pela rede**. Ela vem de uma tabela fixa, [`knowledge/regras.json`](knowledge/regras.json), consultada pela classe prevista.

## 2. Dataset

Não encontramos um dataset público com as 6 classes juntas, então combinamos três:

| dataset | origem e link | licença | usado para |
|---|---|---|---|
| **GIGO** (Garbage In, Garbage Out) | fotos de rua de Amsterdã, 24.999 imagens. https://doi.org/10.21942/uva.20750044 | CC BY 4.0 | `sem_problema`, `lixo_acumulado`, `volumosos` |
| **Clean-Dirty Containers in Montevideo** (v6.1) | fotos de contêineres de lixo limpos e sujos em Montevidéu, 2.307 fotos. https://www.kaggle.com/datasets/rodrigolaguna/clean-dirty-containers-in-montevideo | CC BY 4.0 | `sem_problema`, `lixeira_transbordando` |
| **RSU** (4 projetos no Roboflow Universe) | quadros de vídeo de ruas brasileiras, com caixas marcando entulho, galhada e lixo. https://universe.roboflow.com/volumeestimation/rsu-detect, https://universe.roboflow.com/volumeestimation/rsu_split, https://universe.roboflow.com/teste-drgsc/rsu_detect_2, https://universe.roboflow.com/teste-drgsc/rsu_detect_two | CC BY 4.0 | `entulho`, `restos_de_poda`, `lixo_acumulado`, `sem_problema` |

Como preparamos os dados:
- Convertemos os rótulos originais para as nossas 6 classes ([`data/mapeamento_classes.csv`](data/mapeamento_classes.csv)).
- No RSU, o objeto é pequeno na foto, então recortamos um quadrado em volta dele.
- No GIGO, cortamos a parte de baixo da foto, onde aparece o painel do carro.
- Limitamos quantas imagens cada fonte coloca em cada classe, para nenhuma dominar.

**Divisão treino / validação / teste.** Para o teste não ter fotos quase iguais às do treino, dividimos por grupo:
- no GIGO, por dia de gravação, usando o teste oficial do dataset;
- no RSU, por vídeo;
- em Montevidéu, por local.

Também removemos do teste e da validação as imagens quase idênticas a alguma do treino. A seed é fixa (42), e a lista de arquivos de cada parte está em [`data/splits/`](data/splits/).

| classe | treino | validação | teste |
|---|---:|---:|---:|
| `sem_problema` | 1.478 | 425 | 441 |
| `lixo_acumulado` | 1.614 | 313 | 273 |
| `entulho` | 1.077 | 216 | 216 |
| `volumosos` | 1.433 | 263 | 304 |
| `restos_de_poda` | 345 | 67 | 68 |
| `lixeira_transbordando` | 1.147 | 203 | 202 |
| **total** | **7.094** | **1.487** | **1.504** |

As imagens não vão no ZIP, porque são cerca de 11 GB. Para baixar e preparar:

```powershell
pip install -r requirements.txt
$env:ROBOFLOW_API_KEY = "sua chave"
$env:KAGGLE_API_TOKEN = "seu token"
python src/download_data.py --raw C:/ia/data/raw
python src/prepare_data.py --raw C:/ia/data/raw --out C:/ia/data/processed
```

## 3. Técnicas utilizadas

A rede foi escrita por nós em PyTorch, no arquivo [`src/model.py`](src/model.py). Não usamos nenhuma rede pronta nem pesos pré-treinados.

| etapa | camadas | saída |
|---|---|---|
| entrada | foto RGB normalizada | 3 × 160 × 160 |
| camada inicial | Conv 3×3 → BatchNorm → ReLU | 32 × 160 × 160 |
| 5 blocos | 2 × (Conv 3×3 → BatchNorm), ReLU, soma com o atalho e MaxPool | 32 → 64 → 128 → 256 → 256 canais; a imagem cai pela metade em cada bloco, até 5 × 5 |
| final | Global Average Pooling → Dropout 0,3 → Linear | 6 classes |

- **Parâmetros:** 2.408.614.
- **Ativações:** ReLU nas camadas internas; softmax na saída, para virar probabilidade.
- **Atalho (conexão residual):** a entrada de cada bloco é somada à saída dele. A ideia veio da ResNet, mas a implementação é nossa.
- **Função de perda:** CrossEntropy, com peso maior para as classes com menos fotos (como `restos_de_poda`) e label smoothing de 0,05.
- **Otimizador:** AdamW, com taxa de aprendizado de 0,001 diminuindo aos poucos (cosine).
- **Pré-processamento:** as fotos são redimensionadas para 160×160 e normalizadas com a média e o desvio do treino.
- **Data augmentation (só no treino):** recorte aleatório, espelhamento, rotação leve e variação de cor.
- **Bibliotecas:** PyTorch, torchvision, NumPy, pandas, scikit-learn, Pillow, ImageHash e Matplotlib ([`requirements.txt`](requirements.txt)).

## 4. Treinamento

```powershell
python src/train.py
```

**Parâmetros principais:**

| parâmetro | valor |
|---|---|
| tamanho da imagem | 160 |
| máximo de épocas | 60 |
| tamanho do lote | 64 |
| taxa de aprendizado | 0,001 |
| weight decay | 0,0005 |
| dropout | 0,3 |
| early stopping | para depois de 12 épocas sem melhorar na validação |
| seed | 42 |

- **Hardware:** NVIDIA GTX 1060 6 GB, 32 GB de RAM, Windows 11. O código também roda sem placa de vídeo, só que mais devagar.
- **Onde o modelo é salvo:** `models/modelo_treinado.pt`. O arquivo guarda os pesos, os nomes das classes, o tamanho da imagem e a normalização.
- **Registro do treino:** `results/config_treino.json` e `results/historico_treino.csv`.

**Resultado:** o treino rodou 49 épocas (77 minutos). A melhor época foi a 37, com **F1-macro de 0,769 na validação** (acurácia de 77%). Depois disso a rede começou a decorar o treino (overfitting), e o early stopping parou o treino.

![Curvas de treino](results/curvas_treino.png)

**Experimentos:** treinamos mais duas versões, cada uma tirando uma técnica, e comparamos pela validação:

| versão | F1 na validação |
|---|---:|
| **completa (escolhida)** | **0,769** |
| sem o atalho residual (`--sem-residual`) | 0,764 |
| sem data augmentation (`--sem-augmentation`) | 0,737 |

- Sem augmentation, a rede decorou o treino: acertou 99,9% do treino, mas foi pior na validação.
- Sem o atalho, o resultado final ficou parecido, mas a rede demorou mais para aprender: a melhor época foi a 54, contra a 37.
- As curvas desses dois treinos estão em `results/sem_aug_curvas_treino.png` e `results/sem_residual_curvas_treino.png`.

## 5. Avaliação

```powershell
python src/evaluate.py
```

O `evaluate.py` usa **só o conjunto de teste**, que não foi usado no treino nem para escolher nada. Ele gera:
- `results/metricas.md`;
- `results/matriz_confusao.png`;
- `results/acertos.png` e `results/erros.png`.

**Resultado no teste (1.504 imagens):** acurácia de **71,9%** e F1-macro de **0,727**. Chutando ao acaso, a acurácia seria 16,7%.

| classe | precisão | recall | F1 |
|---|---:|---:|---:|
| `sem_problema` | 0,75 | 0,71 | 0,73 |
| `lixo_acumulado` | 0,64 | 0,45 | 0,53 |
| `entulho` | 0,84 | 0,73 | 0,78 |
| `volumosos` | 0,62 | 0,80 | 0,70 |
| `restos_de_poda` | 0,64 | 0,93 | 0,75 |
| `lixeira_transbordando` | 0,84 | 0,90 | 0,87 |

![Matriz de confusão](results/matriz_confusao.png)

![Acertos](results/acertos.png)

![Erros](results/erros.png)

**Comentários:**
- A rede vai melhor em `lixeira_transbordando` e `entulho`.
- O erro mais comum é confundir `lixo_acumulado` com `volumosos`, principalmente nas fotos de Amsterdã. Nelas, os objetos aparecem pequenos e muitas vezes juntos.
- Quando a confiança é de 0,6 ou mais, a rede acerta 83%. Os outros casos (32% das fotos) vão para revisão humana.

**Limitações:**
- As fotos são de Amsterdã, Montevidéu e de uma cidade brasileira.
- Algumas classes vêm de uma fonte só.
- Cada foto recebe um único rótulo, mesmo quando tem mais de um problema.
- `restos_de_poda` tem poucas imagens.
- A informação legal é só informativa: quem autua é a fiscalização.

## 6. Uso

O `predict.py` carrega o modelo salvo e classifica fotos novas, sem treinar nada. Ele aceita uma foto ou uma pasta:

```powershell
python src/predict.py samples/
python src/predict.py --model models/modelo_treinado.pt caminho/da/foto.jpg
python src/predict.py samples/ --json
```

A pasta `samples/` tem 8 fotos de exemplo, tiradas do conjunto de teste dos datasets acima.

**Exemplo** (entrada `samples/01_entulho.jpg`):

```
Imagem: samples\01_entulho.jpg
Classe prevista: entulho  (confiança 99.7%)
Top-3: entulho 99.7% | restos_de_poda 0.1% | sem_problema 0.1%
Responsável: O gerador do resíduo é o responsável pela destinação (CONAMA 307/2002); a remoção em via pública é feita pela Comdep.
Ação sugerida: Encaminhar à fiscalização de posturas e solicitar remoção à Comdep.
Provável infração de quem descartou: sim
  - Lei Municipal 7.268/2014 (Petrópolis), art. 2º, caput e §1º, II: entulho: os restos de alvenaria, concreto, madeiras, ferragens, vidros e similares; seu abandono em local público é ato de poluição
  - Resolução CONAMA 307/2002, art. 4º, §1º: os resíduos da construção civil não poderão ser dispostos em áreas de bota-fora, encostas, corpos d'água, lotes vagos
  - Lei 12.305/2010 (PNRS), art. 47, II: é proibido o lançamento in natura a céu aberto de resíduos sólidos
  - Decreto 6.514/2008, art. 62, V e X (casos graves, esfera ambiental): lançar resíduos sólidos em desacordo com as exigências legais; multa de R$ 5 mil a R$ 50 milhões (art. 61)
Multa: Multa inicial de 0,5 UFPE, acrescida de 1 UFPE por reincidência e/ou agravante (art. 6º-A). [...]
(Informação legal de caráter informativo; a autuação depende de fiscalização do órgão competente.)
```

Quando a confiança é baixa, aparece o aviso. Por exemplo, em `samples/07_baixa_confianca.jpg`:

```
Classe prevista: restos_de_poda  (confiança 53.1%)
Top-3: restos_de_poda 53.1% | entulho 44.9% | sem_problema 1.3%
!! Baixa confiança (< 0.60): recomenda-se revisão humana.
```

Com `--json`, a saída traz os campos `classe`, `confianca`, `top3`, `revisao_humana`, `responsavel`, `infracao`, `base_legal` e `multa`.

## 7. Referências

**Datasets**
- Sukel, Rudinac e Worring. *GIGO, Garbage In, Garbage Out: An Urban Garbage Classification Dataset.* MMM 2023. https://doi.org/10.21942/uva.20750044
- Laguna e Moncecchi. *Clean-Dirty Containers in Montevideo.* https://www.kaggle.com/datasets/rodrigolaguna/clean-dirty-containers-in-montevideo
- Projetos RSU no Roboflow Universe: https://universe.roboflow.com/volumeestimation e https://universe.roboflow.com/teste-drgsc

**Leis**
- Lei Municipal 7.268/2014 de Petrópolis: https://sapl.petropolis.rj.leg.br/ta/359/text
- Lei 12.305/2010 (Política Nacional de Resíduos Sólidos): https://www.planalto.gov.br/ccivil_03/_ato2007-2010/2010/lei/l12305.htm
- Resolução CONAMA 307/2002: https://conama.mma.gov.br/?option=com_sisconama&task=arquivo.download&id=305
- Decreto 6.514/2008: https://www.planalto.gov.br/ccivil_03/_ato2007-2010/2008/decreto/d6514.htm
- Lei 9.605/1998: https://www.planalto.gov.br/ccivil_03/leis/l9605.htm

**Técnicas**
- He et al. *Deep Residual Learning for Image Recognition* (ResNet), 2016. Usamos só a ideia do atalho.
- Documentação do PyTorch: https://pytorch.org/docs

## 8. Auxílio por IA

Usamos o **Claude (Anthropic), pelo Claude Code**, para:
- pesquisar datasets e conferir as leis;
- ajudar a escrever e corrigir o código;
- ajudar na documentação.

As decisões e a execução do treino e dos testes foram feitas pelo grupo.
