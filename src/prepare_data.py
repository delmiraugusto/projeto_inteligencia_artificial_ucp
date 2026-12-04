"""
prepare_data.py - Monta o dataset de classificacao a partir das fontes publicas.

O que este script faz (em ordem):
  1. Le as 3 fontes ja baixadas em --raw (ver README, secao "Dataset"):
       - GIGO (Amsterda, fotos de rua, rotulos multirrotulo por imagem)
       - Clean-Dirty Containers in Montevideo (conteineres limpos x sujos)
       - RSU (4 projetos do Roboflow com fotos de ruas brasileiras; deteccao com caixas)
  2. Converte os rotulos originais para as 6 classes do projeto
     (o mapeamento fica documentado em data/mapeamento_classes.csv).
  3. Gera uma imagem 256x256 por exemplo em --out/images/<classe>/.
     - GIGO e Montevideu: a imagem inteira, redimensionada.
     - RSU: um RECORTE em volta do objeto (as caixas ocupam em media 1-3% do quadro;
       a imagem inteira em baixa resolucao nao mostraria o objeto) e um recorte mais
       ABERTO, com mais rua em volta. Para "sem_problema": quadros inteiros sem
       anotacao e trechos grandes de quadros anotados que nao encostam em nenhuma caixa.
  4. Separa treino / validacao / teste SEM VAZAMENTO:
       - GIGO: o teste oficial do dataset (7 dias de gravacao) vira o nosso teste;
         a validacao sai do treino oficial, separada por DIA de gravacao.
       - Montevideu: separacao por conteiner (varias fotos do mesmo conteiner
         ficam sempre na mesma particao).
       - RSU: separacao por VIDEO (quadros do mesmo video sao quase identicos).
     Depois disso, remove de validacao/teste qualquer imagem quase identica
     (hash perceptual) a uma imagem de treino.
  5. Grava os CSVs das particoes em data/splits/.

Nada aqui usa o conjunto de teste para decidir hiperparametros: este script so
separa os dados. Todas as escolhas aleatorias usam --seed (padrao 42).

Uso:
    python src/prepare_data.py --raw C:/ia/data/raw --out C:/ia/data/processed
"""

import argparse
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

from config import CLASSES  # ordem fixa: o indice e a saida da rede (0..5)

TAMANHO_SAIDA = 256  # lado das imagens gravadas; o treino ainda recorta/redimensiona
CORTE_PAINEL_GIGO = 0.18  # fracao inferior dos quadros do GIGO ocupada pelo painel do carro

# Limite de imagens por (fonte, classe). O GIGO tem 15 mil ruas limpas, por exemplo;
# usar todas faria "sem_problema" dominar o treino e deixaria o preparo lento.
# None = usar tudo. A amostragem e aleatoria com a seed e proporcional entre as
# particoes oficiais (o teste e reduzido na mesma proporcao do treino).
LIMITES = {
    ("gigo", "sem_problema"): 1300,
    ("gigo", "lixo_acumulado"): 1100,
    ("gigo", "volumosos"): 2000,
    # Montevideu: todas as fotos. Com mais conteineres LIMPOS do que sujos, "foto de
    # rua de Montevideu" deixa de significar "lixeira transbordando" (atalho visto em teste
    # com fotos novas): a rede precisa olhar o conteiner, nao o cenario.
    ("montevideo", "sem_problema"): None,
    ("montevideo", "lixeira_transbordando"): None,
    ("rsu", "sem_problema"): 1500,
    ("rsu", "lixo_acumulado"): 1100,
    ("rsu", "entulho"): None,
    ("rsu", "restos_de_poda"): None,
}

# Rotulos originais do Roboflow (minusculos) -> classe do projeto.
MAPA_RSU = {
    "entulho_de_construcao": "entulho",
    "construction_debris_and_materials": "entulho",
    "restos_podas_de_arvore": "restos_de_poda",
    "galhada": "restos_de_poda",
    "lixo": "lixo_acumulado",
    "lixo_em_local_inapropriado": "lixo_acumulado",
    "improperly_disposed_waste": "lixo_acumulado",
}

# Projetos do Roboflow, em ordem de preferencia quando o mesmo quadro aparece em
# mais de um projeto, e como cada um redimensionou o quadro original (16:9):
#   "tarja"   -> letterbox: conteudo 640x360 entre tarjas pretas (linhas 140..500)
#   "esticado"-> o 16:9 foi esticado para 640x640 (desfazemos voltando a 640x360)
PROJETOS_RSU = [
    ("rsu-detect_v24", "tarja"),
    ("rsu_split_v2", "esticado"),
    ("rsu_detect_2_v9", "esticado"),
    ("rsu_detect_two_v13", "esticado"),
]
QUADRO_W, QUADRO_H = 640, 360


# ----------------------------------------------------------------------------- utilidades

def salvar_quadrado(img: Image.Image, destino: Path) -> None:
    """Redimensiona para TAMANHO_SAIDA x TAMANHO_SAIDA e grava em JPEG."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    img = ImageOps.exif_transpose(img)  # fotos de celular guardam a rotacao no EXIF
    img.convert("RGB").resize((TAMANHO_SAIDA, TAMANHO_SAIDA), Image.BICUBIC).save(destino, quality=92)


def amostrar(itens: list, limite, rng: random.Random) -> list:
    """Sorteia no maximo `limite` itens (reprodutivel pela seed)."""
    if limite is None or len(itens) <= limite:
        return list(itens)
    return rng.sample(itens, limite)


# ----------------------------------------------------------------------------- GIGO

def membros_gigo_inteiros(z: zipfile.ZipFile, mapa_blocos: Path) -> dict:
    """{nome_da_imagem: membro_do_zip} so para imagens totalmente baixadas.

    O download_data.py grava em GIGO.blocos.json quais blocos de 8 MiB do zip
    chegaram (o servidor nao entregava alguns trechos). Uma imagem so e usada se
    todos os bytes dela (cabecalho local + dados comprimidos) estao em blocos validos.
    """
    if not mapa_blocos.exists():  # zip completo baixado de outra forma
        return {Path(i.filename).name: i.filename for i in z.infolist() if i.filename.lower().endswith(".jpg")}
    info = json.loads(mapa_blocos.read_text())
    bloco, ok = info["bloco"], set(info["ok"])
    inteiros = {}
    for i in z.infolist():
        if not i.filename.lower().endswith(".jpg"):
            continue
        ini = i.header_offset
        fim = ini + 30 + len(i.filename.encode()) + len(i.extra) + i.compress_size + 1024  # folga p/ cabecalho
        if all(b in ok for b in range(ini // bloco, fim // bloco + 1)):
            inteiros[Path(i.filename).name] = i.filename
    return inteiros


def classe_gigo(r) -> str | None:
    """Regra multirrotulo -> rotulo unico (documentada no README).

    - garbage == 0                     -> sem_problema
    - bulkywaste == 1                  -> volumosos (prioridade: e o que define o servico de remocao)
    - garbagebag ou cardboard (sem volumoso) -> lixo_acumulado
    - so 'litter' (latas/garrafas soltas)    -> descartada: nao e "lixo acumulado"
      e misturar isso enfraqueceria a classe.
    """
    if r.garbage == 0:
        return "sem_problema"
    if r.bulkywaste == 1:
        return "volumosos"
    if r.garbagebag == 1 or r.cardboard == 1:
        return "lixo_acumulado"
    return None


def preparar_gigo(raw: Path, out: Path, rng: random.Random) -> list[dict]:
    pasta = raw / "gigo"
    ann = pd.read_csv(pasta / "annotations.csv")
    meta = pd.read_csv(pasta / "metadata.csv")
    df = ann.merge(meta[["filename", "date"]], left_on="new_filename", right_on="filename")
    df["classe"] = df.apply(classe_gigo, axis=1)
    df = df[df.classe.notna()]

    # Validacao = ~15% dos DIAS do treino oficial (dias inteiros, para nao vazar cenas).
    dias_treino = sorted(df[df.train == 1].date.unique())
    dias_val = set(rng.sample(dias_treino, max(1, round(0.15 * len(dias_treino)))))

    def particao(r):
        if r.test == 1:
            return "test"
        return "val" if r.date in dias_val else "train"

    df["particao"] = df.apply(particao, axis=1)

    z = zipfile.ZipFile(pasta / "GIGO.zip")
    por_nome = membros_gigo_inteiros(z, pasta / "GIGO.blocos.json")
    tinha = len(df)
    df = df[df.new_filename.isin(por_nome)]
    print(f"  GIGO: {len(df)}/{tinha} imagens elegiveis estao inteiras no zip baixado")

    registros = []
    for classe, grupo in df.groupby("classe"):
        linhas = amostrar(list(grupo.itertuples()), LIMITES[("gigo", classe)], rng)
        for r in linhas:
            membro = por_nome.get(r.new_filename)
            if membro is None:
                continue
            try:
                with z.open(membro) as f:
                    img = Image.open(f)
                    img.load()
            except (zipfile.BadZipFile, OSError):  # CRC errado = trecho nao baixado
                continue
            # Os ~18% de baixo de todo quadro do GIGO sao o painel do carro que filmou:
            # nao tem informacao sobre lixo e so existe nesta fonte -> cortamos.
            img = img.crop((0, 0, img.width, int(img.height * (1 - CORTE_PAINEL_GIGO))))
            nome = f"images/{classe}/gigo_{Path(r.new_filename).stem}.jpg"
            salvar_quadrado(img, out / nome)
            registros.append(dict(arquivo=nome, classe=classe, fonte="gigo",
                                  grupo=f"gigo_dia_{r.date}", particao=r.particao,
                                  origem=r.new_filename))
    return registros


# ----------------------------------------------------------------------------- Montevideu

def grupo_montevideo(r) -> str:
    """Grupo de separacao de uma foto de Montevideu.

    Fotos do mesmo lugar (mesmo conteiner) precisam ficar na mesma particao.
    - com coordenadas: arredondamos lat/lon para 4 casas (~10 m) -> mesmo ponto;
    - sem coordenadas, nome 'NNNNN_k.jpg' (Google Street View): id do conteiner NNNNN;
    - senao: a propria foto e o grupo.
    """
    if pd.notna(r.x_lat) and pd.notna(r.y_lon):
        return f"mvd_geo_{round(r.x_lat, 4)}_{round(r.y_lon, 4)}"
    m = re.search(r"/(\d+)_\d+\.jpe?g$", r.image_path)
    return f"mvd_id_{m.group(1)}" if m else f"mvd_foto_{Path(r.image_path).stem}"


def preparar_montevideo(raw: Path, out: Path, rng: random.Random, seed: int) -> list[dict]:
    """clean -> sem_problema ; dirty -> lixeira_transbordando.

    O arquivo do Kaggle traz varias versoes do dataset (V2..V6.1); usamos so a
    V6.1 (a do artigo), listada pelo CSV de metadados dela.
    """
    mapa = {"clean": "sem_problema", "dirty": "lixeira_transbordando"}
    base = raw / "montevideo" / "clean-dirty-garbage-containers-V6.1"
    meta = pd.read_csv(base / "clean-dirty-garbage-containers" / "clean-dirty-metadata.csv", sep=";")
    itens = []
    for r in meta.itertuples():
        caminho = base / r.image_path
        if caminho.exists():
            itens.append(dict(caminho=caminho, classe=mapa[r.label], grupo=grupo_montevideo(r),
                              origem_foto=r.source))

    # Amostragem por classe (os grupos continuam inteiros na separacao abaixo).
    selecionados = []
    for classe in ("sem_problema", "lixeira_transbordando"):
        da_classe = [i for i in itens if i["classe"] == classe]
        selecionados += amostrar(da_classe, LIMITES[("montevideo", classe)], rng)

    particoes = separar_por_grupo(selecionados, seed)
    registros = []
    for it, part in zip(selecionados, particoes):
        nome = f"images/{it['classe']}/mvd_{it['caminho'].stem}.jpg"
        salvar_quadrado(Image.open(it["caminho"]), out / nome)
        registros.append(dict(arquivo=nome, classe=it["classe"], fonte="montevideo",
                              grupo=it["grupo"], particao=part,
                              origem=f"{it['caminho'].name} ({it['origem_foto']})"))
    return registros


# ----------------------------------------------------------------------------- RSU (Roboflow)

def normalizar_quadro(img: Image.Image, modo: str) -> Image.Image:
    """Desfaz o redimensionamento do Roboflow e devolve o quadro 640x360 (16:9)."""
    if modo == "tarja":
        return img.crop((0, 140, 640, 500))
    return img.resize((QUADRO_W, QUADRO_H), Image.BICUBIC)


def normalizar_caixa(b, modo: str):
    """Converte uma caixa COCO [x, y, w, h] para as coordenadas do quadro 640x360."""
    x, y, w, h = b
    if modo == "tarja":
        return (x, y - 140, w, h)
    s = QUADRO_H / 640
    return (x, y * s, w, h * s)


def carregar_rsu(raw: Path) -> dict:
    """Junta os 4 projetos. Chave = nome do quadro (sem o sufixo '.rf.<hash>' do Roboflow).

    Para cada quadro guardamos: o arquivo do projeto preferido, todas as caixas
    (de todos os projetos, ja normalizadas) e a classe de cada caixa.
    """
    quadros = {}
    for projeto, modo in PROJETOS_RSU:
        base = raw / "roboflow" / projeto
        for sp in ("train", "valid", "test"):
            j = json.loads((base / sp / "_annotations.coco.json").read_text(encoding="utf-8"))
            cats = {c["id"]: c["name"].lower() for c in j["categories"]}
            imgs = {i["id"]: i for i in j["images"]}
            caixas = defaultdict(list)
            for a in j["annotations"]:
                classe = MAPA_RSU.get(cats[a["category_id"]])
                if classe:
                    caixas[a["image_id"]].append((classe, normalizar_caixa(a["bbox"], modo)))
            for iid, im in imgs.items():
                chave = re.sub(r"\.rf\.[0-9a-f]+", "", im["file_name"])
                q = quadros.setdefault(chave, dict(arquivo=None, modo=None, caixas=[]))
                if q["arquivo"] is None:  # primeiro projeto da lista = preferido
                    q["arquivo"], q["modo"] = base / sp / im["file_name"], modo
                q["caixas"] += caixas.get(iid, [])
    return quadros


def video_do_quadro(chave: str) -> str:
    """'GH010085_frame1350_dir_jpg.jpg' -> 'GH010085' ; '<uuid>_frame0800...' -> '<uuid>'."""
    return "rsu_" + re.split(r"_frame", chave)[0].replace("-MP4", "").replace("_MP4", "")


def recorte_em_volta(caixa, rng: random.Random):
    """Janela quadrada centrada no objeto, com contexto.

    Lado = 2x o maior lado da caixa, no minimo 45% da altura do quadro (para ter
    contexto de rua, como numa foto de celular) e no maximo a altura toda.
    """
    x, y, w, h = caixa
    lado = min(QUADRO_H, max(2.0 * max(w, h), 0.45 * QUADRO_H))
    cx, cy = x + w / 2, y + h / 2
    # Pequeno deslocamento aleatorio para o objeto nao ficar sempre no centro exato.
    cx += rng.uniform(-0.15, 0.15) * lado
    cy += rng.uniform(-0.15, 0.15) * lado
    x0 = min(max(0, cx - lado / 2), QUADRO_W - lado)
    y0 = min(max(0, cy - lado / 2), QUADRO_H - lado)
    return (x0, y0, x0 + lado, y0 + lado)


def area_util(img: Image.Image):
    """Retangulo (x0, y0, x1, y1) sem as tarjas pretas que alguns videos tem nas laterais."""
    a = np.asarray(img.convert("L"), dtype=np.float32)
    cols = np.where(a.mean(axis=0) > 12)[0]
    rows = np.where(a.mean(axis=1) > 12)[0]
    if len(cols) == 0 or len(rows) == 0:
        return (0, 0, img.width, img.height)
    return (cols[0], rows[0], cols[-1] + 1, rows[-1] + 1)


def ajustar_a_area_util(janela, util):
    """Desloca (e, se preciso, encolhe) a janela quadrada para caber na area util."""
    x0, y0, x1, y1 = janela
    lado = min(x1 - x0, util[2] - util[0], util[3] - util[1])
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    nx0 = min(max(util[0], cx - lado / 2), util[2] - lado)
    ny0 = min(max(util[1], cy - lado / 2), util[3] - lado)
    return (nx0, ny0, nx0 + lado, ny0 + lado)


def recorte_aberto(caixa):
    """Janela quadrada bem maior que o objeto (4x, no minimo 80% da altura do quadro).

    Imita a foto de celular tirada de longe, com bastante rua em volta do objeto.
    """
    x, y, w, h = caixa
    lado = min(QUADRO_H, max(4.0 * max(w, h), 0.8 * QUADRO_H))
    cx, cy = x + w / 2, y + h / 2
    x0 = min(max(0, cx - lado / 2), QUADRO_W - lado)
    y0 = min(max(0, cy - lado / 2), QUADRO_H - lado)
    return (x0, y0, x0 + lado, y0 + lado)


def janela_limpa(caixas, rng: random.Random, tentativas: int = 15):
    """Janela grande (60-85% da altura) que nao encosta em NENHUMA caixa anotada.

    Usada para tirar "rua sem problema" brasileira tambem dos quadros que tem lixo
    em outro ponto. Fica nos 85% de cima (embaixo aparece o capo do carro).
    """
    for _ in range(tentativas):
        lado = rng.uniform(0.6, 0.85) * QUADRO_H
        x0 = rng.uniform(0, QUADRO_W - lado)
        y0 = rng.uniform(0, 0.85 * QUADRO_H - lado)
        j = (x0, y0, x0 + lado, y0 + lado)
        if not any(x < j[2] and x + w > j[0] and y < j[3] and y + h > j[1] for _, (x, y, w, h) in caixas):
            return j
    return None


def centro_dentro(caixa, janela) -> bool:
    x, y, w, h = caixa
    cx, cy = x + w / 2, y + h / 2
    return janela[0] <= cx <= janela[2] and janela[1] <= cy <= janela[3]


def preparar_rsu(raw: Path, out: Path, rng: random.Random, seed: int) -> list[dict]:
    quadros = carregar_rsu(raw)
    # Cada candidato: (chave, classe, janela, tipo). Tipos:
    #   recorte -> janela justa em volta do objeto (ou recorte aleatorio de rua limpa)
    #   aberto  -> janela larga em volta do objeto, com bastante rua (foto "de longe")
    #   inteiro -> quadro inteiro de rua sem nenhuma anotacao (vista larga de rua limpa)
    #   limpo   -> janela grande, sem encostar em nenhuma caixa, de um quadro anotado
    # Os tipos "aberto", "inteiro" e "limpo" existem porque, sem eles, a rede nunca via
    # uma rua brasileira inteira e aprendia "rua larga com ceu = Montevideu = lixeira".
    candidatos = []
    descartes = Counter()
    for chave, q in sorted(quadros.items()):
        if not q["caixas"]:
            # Quadro que NENHUM dos 4 projetos anotou -> rua sem problema (brasileira).
            # O recorte fica nos 85% de cima do quadro: embaixo aparece o capo do carro
            # que filmou, e a rede poderia aprender "capo = rua limpa" (atalho falso).
            topo_util = 0.85 * QUADRO_H
            lado = rng.uniform(0.45, 0.85) * QUADRO_H
            x0 = rng.uniform(0, QUADRO_W - lado)
            y0 = rng.uniform(0, topo_util - lado)
            candidatos.append((chave, "sem_problema", (x0, y0, x0 + lado, y0 + lado), "recorte"))
            candidatos.append((chave, "sem_problema", (0, 0, QUADRO_W, topo_util), "inteiro"))
            continue
        j = janela_limpa(q["caixas"], rng)
        if j is not None:
            candidatos.append((chave, "sem_problema", j, "limpo"))
        # Um recorte por classe presente no quadro. Tentamos as caixas dessa classe da
        # maior para a menor e ficamos com o primeiro recorte que nao contem o centro
        # de nenhuma caixa de OUTRA classe (senao o rotulo do recorte seria ambiguo).
        for classe in sorted({c for c, _ in q["caixas"]}):
            caixas_cls = sorted((b for c, b in q["caixas"] if c == classe),
                                key=lambda b: b[2] * b[3], reverse=True)
            janela = None
            for b in caixas_cls:
                tentativa = recorte_em_volta(b, rng)
                if not any(c != classe and centro_dentro(o, tentativa) for c, o in q["caixas"]):
                    janela = tentativa
                    break
            if janela is None:
                descartes[classe] += 1
                continue
            candidatos.append((chave, classe, janela, "recorte"))
            aberta = recorte_aberto(caixas_cls[0])
            if not any(c != classe and centro_dentro(o, aberta) for c, o in q["caixas"]):
                candidatos.append((chave, classe, aberta, "aberto"))
    print("  RSU: recortes descartados por ambiguidade:", dict(descartes))
    print("  RSU: candidatos por tipo:", dict(Counter((c[1], c[3]) for c in candidatos)))

    selecionados = []
    for classe in sorted({c[1] for c in candidatos}):
        da_classe = [c for c in candidatos if c[1] == classe]
        selecionados += amostrar(da_classe, LIMITES[("rsu", classe)], rng)

    itens = [dict(chave=k, classe=c, janela=j, tipo=t, grupo=video_do_quadro(k)) for k, c, j, t in selecionados]
    particoes = separar_por_grupo(itens, seed)
    registros = []
    for it, part in zip(itens, particoes):
        q = quadros[it["chave"]]
        quadro = normalizar_quadro(Image.open(q["arquivo"]).convert("RGB"), q["modo"])
        util = area_util(quadro)
        if it["tipo"] == "inteiro":  # retangulo 16:9 (sem tarjas), achatado para quadrado como na inferencia
            x0, y0, x1, y1 = it["janela"]
            janela = (max(x0, util[0]), max(y0, util[1]), min(x1, util[2]), min(y1, util[3]))
        else:
            janela = ajustar_a_area_util(it["janela"], util)
        recorte = quadro.crop(tuple(int(round(v)) for v in janela))
        stem = Path(it["chave"]).stem.replace("_jpg", "")
        sufixo = "" if it["tipo"] == "recorte" else f"_{it['tipo']}"
        nome = f"images/{it['classe']}/rsu_{stem}{sufixo}.jpg"
        salvar_quadrado(recorte, out / nome)
        registros.append(dict(arquivo=nome, classe=it["classe"], fonte="rsu",
                              grupo=it["grupo"], particao=part, origem=f"{it['chave']} ({it['tipo']})"))
    return registros


# ----------------------------------------------------------------------------- separacao

def separar_por_grupo(itens: list[dict], seed: int) -> list[str]:
    """~70/15/15 estratificado por classe, mantendo cada grupo inteiro numa particao.

    Usa StratifiedGroupKFold com 7 dobras: 1 dobra = teste, 1 = validacao, 5 = treino.
    """
    y = [CLASSES.index(i["classe"]) for i in itens]
    g = [i["grupo"] for i in itens]
    skf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    dobra = np.zeros(len(itens), dtype=int)
    for k, (_, idx) in enumerate(skf.split(np.zeros(len(y)), y, g)):
        dobra[idx] = k
    return ["test" if d == 0 else "val" if d == 1 else "train" for d in dobra]


def remover_quase_duplicatas(df: pd.DataFrame, out: Path, limiar: int = 4) -> pd.DataFrame:
    """Tira de val/test imagens quase iguais (hash perceptual) a alguma de treino.

    pHash de 64 bits; distancia de Hamming <= limiar = praticamente a mesma imagem.
    """
    hashes = np.array([int(str(imagehash.phash(Image.open(out / a))), 16) for a in df.arquivo],
                      dtype=np.uint64)
    bits = np.unpackbits(hashes.view(np.uint8).reshape(-1, 8), axis=1)
    treino = bits[(df.particao == "train").to_numpy()]
    remover = []
    for i in np.where((df.particao != "train").to_numpy())[0]:
        dist = (treino != bits[i]).sum(axis=1)
        if dist.min() <= limiar:
            remover.append(i)
    print(f"  quase-duplicatas de treino removidas de val/test: {len(remover)}")
    return df.drop(df.index[remover]).reset_index(drop=True)


# ----------------------------------------------------------------------------- main

def gravar_mapeamento(destino: Path) -> None:
    linhas = [
        ("GIGO", "garbage=0", "sem_problema", "rua sem nenhum tipo de lixo"),
        ("GIGO", "bulkywaste=1", "volumosos", "tem volumoso (com ou sem outros rotulos)"),
        ("GIGO", "garbagebag=1 ou cardboard=1, sem bulkywaste", "lixo_acumulado", ""),
        ("GIGO", "apenas litter", "(descartada)", "lixo miudo solto; nao e lixo acumulado"),
        ("Montevideo", "clean", "sem_problema", "conteiner limpo"),
        ("Montevideo", "dirty", "lixeira_transbordando", "conteiner sujo/transbordando"),
        ("RSU (Roboflow)", "quadro sem nenhuma caixa em nenhum projeto", "sem_problema",
         "recorte aleatorio + quadro inteiro"),
        ("RSU (Roboflow)", "trecho de quadro anotado sem nenhuma caixa", "sem_problema",
         "janela grande que nao encosta em nenhuma caixa"),
    ] + [("RSU (Roboflow)", k, v, "recorte justo e recorte aberto em volta da caixa da classe")
         for k, v in MAPA_RSU.items()]
    destino.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(linhas, columns=["fonte", "rotulo_original", "classe_projeto", "observacao"]) \
        .to_csv(destino, index=False, encoding="utf-8")


def main():
    raiz_projeto = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("C:/ia/data/raw"), help="pasta com os downloads")
    ap.add_argument("--out", type=Path, default=Path("C:/ia/data/processed"), help="onde gravar as imagens")
    ap.add_argument("--splits", type=Path, default=raiz_projeto / "data" / "splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fontes", default="gigo,montevideo,rsu", help="lista separada por virgula")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    fontes = args.fontes.split(",")

    registros = []
    if "rsu" in fontes:
        print("Preparando RSU (Roboflow)...")
        registros += preparar_rsu(args.raw, args.out, rng, args.seed)
    if "montevideo" in fontes:
        print("Preparando Montevideu...")
        registros += preparar_montevideo(args.raw, args.out, rng, args.seed)
    if "gigo" in fontes:
        print("Preparando GIGO...")
        registros += preparar_gigo(args.raw, args.out, rng)

    df = pd.DataFrame(registros)
    df = remover_quase_duplicatas(df, args.out)

    # Garantia final: nenhum grupo (dia/conteiner/video) aparece em duas particoes.
    vazados = df.groupby("grupo").particao.nunique()
    assert (vazados == 1).all(), f"grupos em mais de uma particao: {list(vazados[vazados > 1].index)[:5]}"

    args.splits.mkdir(parents=True, exist_ok=True)
    for part in ("train", "val", "test"):
        df[df.particao == part].drop(columns="particao").to_csv(
            args.splits / f"{part}.csv", index=False, encoding="utf-8")
    gravar_mapeamento(args.splits.parent / "mapeamento_classes.csv")

    tabela = pd.crosstab([df.classe, df.fonte], df.particao)[["train", "val", "test"]]
    print(tabela)
    print("CSVs gravados em", args.splits)


if __name__ == "__main__":
    main()
