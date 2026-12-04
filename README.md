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
| **Clean-Dirty Containers in Montevideo** (v6.1) | fotos de contêineres de lixo limpos e sujos em Montevidéu, 3.412 fotos. https://www.kaggle.com/datasets/rodrigolaguna/clean-dirty-containers-in-montevideo | CC BY 4.0 | `sem_problema`, `lixeira_transbordando` |
| **RSU** (4 projetos no Roboflow Universe) | quadros de vídeo de ruas brasileiras, com caixas marcando entulho, galhada e lixo. https://universe.roboflow.com/volumeestimation/rsu-detect, https://universe.roboflow.com/volumeestimation/rsu_split, https://universe.roboflow.com/teste-drgsc/rsu_detect_2, https://universe.roboflow.com/teste-drgsc/rsu_detect_two | CC BY 4.0 | `entulho`, `restos_de_poda`, `lixo_acumulado`, `sem_problema` |

Como preparamos os dados:
- Convertemos os rótulos originais para as nossas 6 classes ([`data/mapeamento_classes.csv`](data/mapeamento_classes.csv)).
- No RSU, o objeto é pequeno na foto, então recortamos um quadrado em volta dele. Cada objeto gera dois recortes: um justo e um mais aberto, com mais rua em volta.
- Do RSU também tiramos ruas brasileiras **sem problema**: quadros inteiros sem nenhuma marcação e pedaços grandes de quadros que não encostam em nenhum objeto marcado.
- De Montevidéu usamos todas as fotos (mais contêineres limpos do que sujos).
- No GIGO, cortamos a parte de baixo da foto, onde aparece o painel do carro.
- Limitamos quantas imagens cada fonte coloca em cada classe, para nenhuma dominar.

O recorte aberto, as ruas brasileiras sem problema e o uso de todas as fotos de Montevidéu foram acrescentados depois de testar a rede com fotos novas (ver a seção 5.1).

**Divisão treino / validação / teste.** Para o teste não ter fotos quase iguais às do treino, dividimos por grupo:
- no GIGO, por dia de gravação, usando o teste oficial do dataset;
- no RSU, por vídeo;
- em Montevidéu, por local.

Também removemos do teste e da validação as imagens quase idênticas a alguma do treino. A seed é fixa (42), e a lista de arquivos de cada parte está em [`data/splits/`](data/splits/).

| classe | treino | validação | teste |
|---|---:|---:|---:|
| `sem_problema` | 3.316 | 540 | 742 |
| `lixo_acumulado` | 1.630 | 307 | 263 |
| `entulho` | 2.080 | 413 | 418 |
| `volumosos` | 1.408 | 295 | 297 |
| `restos_de_poda` | 656 | 130 | 131 |
| `lixeira_transbordando` | 1.148 | 205 | 198 |
| **total** | **10.238** | **1.890** | **2.049** |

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
- **Data augmentation (só no treino):** recorte aleatório, espelhamento, rotação leve, variação de cor e, às vezes, borrão ou perda de resolução (para a nitidez da foto não virar pista da classe).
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

**Resultado:** o treino rodou 59 épocas (88 minutos). A melhor época foi a 47, com **F1-macro de 0,720 na validação** (acurácia de 73%). Depois disso a validação parou de melhorar enquanto o treino continuava subindo (overfitting), e o early stopping parou o treino.

No Windows, se aparecer o erro de memória `1455` durante o treino, use `python src/train.py --workers 0` (foi assim que rodamos o modelo final).

![Curvas de treino](results/curvas_treino.png)

**Experimentos:** na primeira versão dos dados (antes da seção 5.1), treinamos mais duas versões, cada uma tirando uma técnica, e comparamos pela validação:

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

**Resultado no teste (2.049 imagens):** acurácia de **69,6%** e F1-macro de **0,674**. Chutando ao acaso, a acurácia seria 16,7%.

| classe | precisão | recall | F1 |
|---|---:|---:|---:|
| `sem_problema` | 0,81 | 0,71 | 0,76 |
| `lixo_acumulado` | 0,50 | 0,39 | 0,44 |
| `entulho` | 0,80 | 0,68 | 0,74 |
| `volumosos` | 0,57 | 0,80 | 0,67 |
| `restos_de_poda` | 0,48 | 0,82 | 0,61 |
| `lixeira_transbordando` | 0,83 | 0,84 | 0,84 |

Por fonte: Montevidéu 87,4%, RSU (Brasil) 69,6% e GIGO (Amsterdã) 57,8%.

![Matriz de confusão](results/matriz_confusao.png)

![Acertos](results/acertos.png)

![Erros](results/erros.png)

**Comentários:**
- A rede vai melhor em `lixeira_transbordando`, `sem_problema` e `entulho`.
- Os erros mais comuns são chamar de `volumosos` uma rua limpa (110 casos) ou um saco de lixo (70 casos), quase sempre nas fotos de Amsterdã. Nelas, os objetos aparecem pequenos numa cena larga e o rótulo vale para a foto inteira.
- `entulho` e `restos_de_poda` se confundem às vezes (63 casos): os dois são montes irregulares no chão.
- Quando a confiança é de 0,6 ou mais, a rede acerta 79%. Os outros casos (26% das fotos) vão para revisão humana, e neles a rede acerta só 43%. Ou seja, a confiança indica bem quando a rede pode estar errada.

### 5.1 Teste com fotos novas e o problema do "atalho"

Depois do primeiro treino, um integrante do grupo testou a rede com 4 fotos que não vêm de nenhum dos três datasets ([`testes_problematicos/`](testes_problematicos/)): três ruas brasileiras limpas e um monte de entulho. **A primeira versão da rede errou as 4**, e com confiança alta:

| foto | o que é | 1ª versão | versão final |
|---|---|---|---|
| `3.png` | rua limpa | lixeira transbordando (82%) | lixeira transbordando (45%, vai para revisão) |
| `4.png` | rua limpa | volumosos (47%) | **sem problema** (45%, vai para revisão) |
| `5.png` | monte de entulho | lixeira transbordando (97%) | lixeira transbordando (68%) |
| `6.png` | rua limpa | lixeira transbordando (63%) | **sem problema** (77%) |

As saídas completas estão em `testes_problematicos/resultado_modelo_antigo.txt` e `resultado_modelo_novo.txt`.

**Por que a rede errou.** Olhando de onde vinham as fotos de cada classe, achamos a causa:
- `lixeira_transbordando` vinha **só de Montevidéu**, de fotos de rua larga, com céu e prédios. Na 1ª versão, a maioria das fotos de Montevidéu era de contêiner sujo.
- A rede aprendeu um **atalho**: "foto de rua larga com céu = Montevidéu = lixeira transbordando". Ela reconhecia o tipo de foto, e não o lixo.
- Quase não havia rua brasileira limpa fotografada inteira: eram só 148 recortes pequenos.
- O `entulho` do treino era sempre um recorte borrado de vídeo. Um entulho nítido, de celular, não parecia com nada que a rede conhecia.

**O que mudamos.**
- Usamos todas as fotos de Montevidéu: agora há mais contêineres limpos (1.799) do que sujos (1.551), e a rede precisa olhar o contêiner, não a rua.
- Acrescentamos 1.500 ruas brasileiras sem problema (quadros inteiros e pedaços grandes de quadros sem lixo).
- Acrescentamos recortes mais abertos de entulho, poda e lixo.
- Colocamos borrão e perda de resolução no data augmentation.
- Treinamos de novo, escolhendo o modelo pela validação, e avaliamos no teste uma única vez.

**Resultado.**
- A rede passou a acertar 2 das 4 fotos. Nas outras 2, a confiança caiu bastante, e a foto 3 agora vai para revisão humana.
- O número no teste caiu de 71,9% para 69,6%. Isso não quer dizer que a rede piorou: o teste agora é outro, maior e mais variado (mais ruas brasileiras e contêineres limpos), e por isso é mais difícil.
- Preferimos a versão nova porque ela erra menos em fotos que não vêm dos datasets, que é o uso real.
- O entulho de celular (foto 5) continua sendo o caso mais difícil, porque ainda não há foto desse tipo no treino.

**Lição:** um bom número no teste não garante que a rede aprendeu a coisa certa. Quando o teste vem das mesmas fontes que o treino, ele também tem o mesmo atalho e não o denuncia. Testar com fotos de fora foi o que revelou o problema.

**Limitações:**
- As fotos de treino são de Amsterdã, Montevidéu e de uma cidade brasileira, não de Petrópolis.
- `lixeira_transbordando` e `volumosos` ainda vêm de uma fonte só cada uma, então o atalho pode continuar em parte.
- Faltam fotos de celular de entulho e de lixo em ruas brasileiras. Seria o próximo passo para melhorar a rede.
- Cada foto recebe um único rótulo, mesmo quando tem mais de um problema.
- A informação legal é só informativa: quem autua é a fiscalização.

## 6. Uso

O `predict.py` carrega o modelo salvo e classifica fotos novas, sem treinar nada. Ele aceita uma foto ou uma pasta:

```powershell
python src/predict.py samples/
python src/predict.py --model models/modelo_treinado.pt caminho/da/foto.jpg
python src/predict.py samples/ --json
```

A pasta `samples/` tem 8 fotos de exemplo, tiradas do conjunto de teste dos datasets acima. A pasta `testes_problematicos/` tem as 4 fotos de fora dos datasets da seção 5.1.

**Exemplo** (entrada `samples/01_entulho.jpg`):

```
Imagem: samples\01_entulho.jpg
Classe prevista: entulho  (confiança 98.0%)
Top-3: entulho 98.0% | lixeira_transbordando 0.9% | volumosos 0.5%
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
Classe prevista: lixo_acumulado  (confiança 55.9%)
Top-3: lixo_acumulado 55.9% | entulho 29.6% | sem_problema 8.0%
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
