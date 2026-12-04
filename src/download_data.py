"""
download_data.py - Baixa as fontes publicas usadas no projeto para --raw.

Fontes (licencas e links no README):
  gigo       GIGO: Garbage In, Garbage Out (figshare, CC BY 4.0) - sem cadastro
  montevideo Clean-Dirty Containers in Montevideo (Kaggle, CC BY 4.0) - precisa de token do Kaggle
  roboflow   4 projetos RSU do Roboflow Universe (CC BY 4.0) - precisa de chave do Roboflow

Credenciais: lidas das variaveis de ambiente ROBOFLOW_API_KEY e KAGGLE_API_TOKEN
(ou de um arquivo .env passado em --env). Nunca sao impressas.

Observacao sobre o GIGO: em dez/2026 o servidor do figshare nao entregava alguns
trechos do GIGO.zip (7,5 GB) - pedidos de certas faixas de bytes voltavam vazios.
Por isso o zip e baixado em blocos de 8 MiB: os blocos que chegam sao gravados no
lugar certo do arquivo e a lista de blocos validos fica em GIGO.blocos.json.
O prepare_data.py so extrai imagens que estejam inteiras em blocos validos.
Rodar de novo tenta apenas os blocos que faltam.

Uso:
    python src/download_data.py --raw C:/ia/data/raw --env C:/ia/.env
    python src/download_data.py --fontes gigo
"""

import argparse
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

FIGSHARE = "https://ndownloader.figshare.com/files/{}"
GIGO_ARQUIVOS = {"annotations.csv": 37403122, "metadata.csv": 37403125, "GIGO.zip": 37403119}
GIGO_TAMANHO = 7_540_988_255
BLOCO = 8 * 2**20

KAGGLE_DATASET = "rodrigolaguna/clean-dirty-containers-in-montevideo"

# (workspace, projeto, versao). Versoes SEM augmentation quando o projeto oferece;
# o rsu_split so tem versoes aumentadas - as copias sao removidas no preparo.
ROBOFLOW = [
    ("volumeestimation", "rsu-detect", 24),
    ("volumeestimation", "rsu_split", 2),
    ("teste-drgsc", "rsu_detect_2", 9),
    ("teste-drgsc", "rsu_detect_two", 13),
]


# ----------------------------------------------------------------------------- GIGO

def _url_assinada(sessao, file_id):
    # O figshare redireciona para uma URL assinada que expira em segundos;
    # por isso pedimos uma nova a cada bloco.
    r = sessao.get(FIGSHARE.format(file_id), allow_redirects=False, timeout=60)
    return r.headers["Location"]


def _baixar_bloco(i, destino, file_id):
    sessao = requests.Session()
    ini = i * BLOCO
    fim = min(ini + BLOCO, GIGO_TAMANHO) - 1
    for _ in range(3):
        try:
            r = sessao.get(_url_assinada(sessao, file_id), headers={"Range": f"bytes={ini}-{fim}"},
                           timeout=120)
            if r.status_code == 206 and len(r.content) == fim - ini + 1:
                with open(destino, "r+b") as f:
                    f.seek(ini)
                    f.write(r.content)
                return i, True
        except requests.RequestException:
            pass
        time.sleep(2)
    return i, False


def baixar_gigo(raw: Path, workers: int = 8):
    pasta = raw / "gigo"
    pasta.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    for nome in ("annotations.csv", "metadata.csv"):
        if not (pasta / nome).exists():
            (pasta / nome).write_bytes(s.get(FIGSHARE.format(GIGO_ARQUIVOS[nome]), timeout=120).content)

    zipf = pasta / "GIGO.zip"
    mapa_f = pasta / "GIGO.blocos.json"
    n_blocos = (GIGO_TAMANHO + BLOCO - 1) // BLOCO
    ok = set(json.loads(mapa_f.read_text())["ok"]) if mapa_f.exists() else set()
    if not zipf.exists() or zipf.stat().st_size != GIGO_TAMANHO:
        with open(zipf, "ab") as f:
            f.truncate(GIGO_TAMANHO)
        if not mapa_f.exists():
            ok = set()
    faltam = [i for i in range(n_blocos) if i not in ok]
    print(f"GIGO.zip: {len(ok)}/{n_blocos} blocos ja baixados; tentando {len(faltam)}")
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(_baixar_bloco, i, zipf, GIGO_ARQUIVOS["GIGO.zip"]) for i in faltam]
        for k, fut in enumerate(as_completed(futs), 1):
            i, sucesso = fut.result()
            if sucesso:
                ok.add(i)
            if k % 50 == 0 or k == len(futs):
                mapa_f.write_text(json.dumps({"bloco": BLOCO, "tamanho": GIGO_TAMANHO, "ok": sorted(ok)}))
                print(f"  {k}/{len(futs)} tentados, {len(ok)}/{n_blocos} validos", flush=True)
    print(f"GIGO.zip: {len(ok)}/{n_blocos} blocos validos ({100 * len(ok) / n_blocos:.0f}%)")


# ----------------------------------------------------------------------------- Kaggle

def baixar_montevideo(raw: Path):
    if not os.environ.get("KAGGLE_API_TOKEN") and not (Path.home() / ".kaggle" / "kaggle.json").exists():
        sys.exit("Defina KAGGLE_API_TOKEN (ou crie ~/.kaggle/kaggle.json) para baixar do Kaggle.")
    destino = raw / "montevideo"
    destino.mkdir(parents=True, exist_ok=True)
    kaggle = Path(sys.executable).with_name("kaggle.exe" if os.name == "nt" else "kaggle")
    subprocess.run([str(kaggle), "datasets", "download", KAGGLE_DATASET, "-p", str(destino), "--unzip"],
                   check=True)
    # O arquivo do Kaggle traz todas as versoes (V2..V6.1); o preparo usa apenas a V6.1.


# ----------------------------------------------------------------------------- Roboflow

def baixar_roboflow(raw: Path):
    chave = os.environ.get("ROBOFLOW_API_KEY")
    if not chave:
        sys.exit("Defina ROBOFLOW_API_KEY para baixar do Roboflow.")
    for ws, proj, ver in ROBOFLOW:
        destino = raw / "roboflow" / f"{proj}_v{ver}"
        if destino.exists():
            print("ja existe:", destino)
            continue
        url = f"https://api.roboflow.com/{ws}/{proj}/{ver}/coco"
        for _ in range(60):  # o Roboflow gera o export sob demanda (status 202 enquanto prepara)
            j = requests.get(url, params={"api_key": chave}, timeout=120).json()
            link = (j.get("export") or {}).get("link")
            if link:
                break
            time.sleep(10)
        else:
            sys.exit(f"export do Roboflow nao ficou pronto: {proj} v{ver}")
        conteudo = requests.get(link, timeout=600).content
        destino.mkdir(parents=True)
        zipfile.ZipFile(io.BytesIO(conteudo)).extractall(destino)
        print(f"{proj} v{ver}: {len(conteudo) / 2**20:.0f} MB -> {destino}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("C:/ia/data/raw"))
    ap.add_argument("--env", type=Path, help="arquivo .env com ROBOFLOW_API_KEY e KAGGLE_API_TOKEN")
    ap.add_argument("--fontes", default="gigo,montevideo,roboflow")
    args = ap.parse_args()
    if args.env:
        from dotenv import load_dotenv
        load_dotenv(args.env)
    fontes = args.fontes.split(",")
    if "roboflow" in fontes:
        baixar_roboflow(args.raw)
    if "montevideo" in fontes:
        baixar_montevideo(args.raw)
    if "gigo" in fontes:
        baixar_gigo(args.raw)


if __name__ == "__main__":
    main()
