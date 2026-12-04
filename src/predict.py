"""
predict.py - Programa de inferencia: carrega o modelo salvo e classifica imagens novas.

NAO treina nada. Le do disco o checkpoint (pesos + classes + tamanho de entrada +
media/desvio da normalizacao) e aplica a rede a cada imagem recebida.

Para cada imagem mostra:
  - a classe prevista, a confianca e o top-3;
  - se a confianca ficou abaixo do limiar (padrao 0,6) -> recomenda revisao humana;
  - quem e responsavel pelo servico, se a situacao provavelmente e infracao,
    a base legal e a multa. Essa parte vem da base de conhecimento estatica
    knowledge/regras.json (consultada pela classe), NAO da rede neural.

Uso:
  python src/predict.py samples/foto1.jpg
  python src/predict.py samples/ --json
  python src/predict.py --modelo models/modelo_treinado.pt foto1.jpg foto2.png --limiar 0.7
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps

from config import CONHECIMENTO, MODELOS
from dataset import transform_avaliacao
from model import RedeLimpezaUrbana

EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def listar_imagens(entradas):
    arquivos = []
    for e in map(Path, entradas):
        if e.is_dir():
            arquivos += sorted(p for p in e.rglob("*") if p.suffix.lower() in EXTENSOES)
        elif e.is_file():
            arquivos.append(e)
        else:
            print(f"aviso: '{e}' nao encontrado", file=sys.stderr)
    return arquivos


def carregar(caminho_modelo: Path, disp):
    ck = torch.load(caminho_modelo, map_location=disp, weights_only=False)
    modelo = RedeLimpezaUrbana(**ck["arquitetura"]).to(disp)
    modelo.load_state_dict(ck["pesos"])
    modelo.eval()  # modo de inferencia: desliga dropout e usa as estatisticas fixas do BatchNorm
    return modelo, ck


def texto_multa(regras: dict, ufpe_reais, ano) -> str:
    m = regras["multa_municipal"]
    txt = m["texto"]
    if ufpe_reais:
        reais = lambda v: f"R$ {v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
        txt += (f" Com UFPE = {reais(ufpe_reais)} ({ano or 'ano não informado'}), a multa inicial seria "
                f"{reais(m['inicial_ufpe'] * ufpe_reais)}.")
    return txt


def montar_resultado(arquivo, probs, classes, limiar, regras, ufpe_reais, ano):
    ordem = probs.argsort(descending=True).tolist()
    classe = classes[ordem[0]]
    conf = float(probs[ordem[0]])
    info = regras["classes"][classe]
    base = [f"{regras['normas'][b['norma']]['curto']}, {b['dispositivo']}: {b['resumo']}"
            for b in info["base_legal"]]
    return {
        "arquivo": str(arquivo),
        "classe": classe,
        "confianca": round(conf, 4),
        "top3": [{"classe": classes[i], "probabilidade": round(float(probs[i]), 4)} for i in ordem[:3]],
        "revisao_humana": conf < limiar,
        "responsavel": info["responsavel"],
        "acao_sugerida": info["acao_sugerida"],
        "infracao": info["infracao"],
        "base_legal": base,
        "multa": texto_multa(regras, ufpe_reais, ano) if info["multa"] == "municipal" else None,
        "observacao": info["observacao"],
        "aviso": regras["aviso"],
    }


def imprimir(r: dict, limiar: float):
    nomes_infracao = {True: "sim", False: "não", "depende": "depende do contexto"}
    print("=" * 78)
    print(f"Imagem: {r['arquivo']}")
    print(f"Classe prevista: {r['classe']}  (confiança {100 * r['confianca']:.1f}%)")
    print("Top-3: " + " | ".join(f"{t['classe']} {100 * t['probabilidade']:.1f}%" for t in r["top3"]))
    if r["revisao_humana"]:
        print(f"!! Baixa confiança (< {limiar:.2f}): recomenda-se revisão humana.")
    if r["responsavel"]:
        print(f"Responsável: {r['responsavel']}")
    print(f"Ação sugerida: {r['acao_sugerida']}")
    print(f"Provável infração de quem descartou: {nomes_infracao[r['infracao']]}")
    for b in r["base_legal"]:
        print(f"  - {b}")
    if r["multa"]:
        print(f"Multa: {r['multa']}")
    if r["observacao"]:
        print(f"Obs.: {r['observacao']}")
    print(f"({r['aviso']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entradas", nargs="+", help="arquivo(s) de imagem e/ou pasta(s)")
    ap.add_argument("--modelo", "--model", type=Path, default=MODELOS / "modelo_treinado.pt")
    ap.add_argument("--regras", type=Path, default=CONHECIMENTO)
    ap.add_argument("--limiar", type=float, default=0.6, help="confiança mínima para dispensar revisão humana")
    ap.add_argument("--json", action="store_true", help="saída em JSON (formato para integração com sistemas)")
    ap.add_argument("--ufpe-reais", type=float, default=None, help="valor vigente da UFPE em R$ (opcional)")
    ap.add_argument("--ano-ufpe", type=int, default=None)
    args = ap.parse_args()

    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo, ck = carregar(args.modelo, disp)
    regras = json.loads(args.regras.read_text(encoding="utf-8"))
    tf = transform_avaliacao(ck["tamanho"], ck["media"], ck["desvio"])

    arquivos = listar_imagens(args.entradas)
    if not arquivos:
        sys.exit("Nenhuma imagem encontrada.")

    resultados = []
    with torch.no_grad():
        for arq in arquivos:
            try:
                img = ImageOps.exif_transpose(Image.open(arq)).convert("RGB")
            except OSError as e:
                print(f"aviso: não consegui abrir {arq}: {e}", file=sys.stderr)
                continue
            probs = torch.softmax(modelo(tf(img).unsqueeze(0).to(disp)), dim=1)[0].cpu()
            resultados.append(montar_resultado(arq, probs, ck["classes"], args.limiar, regras,
                                               args.ufpe_reais, args.ano_ufpe))

    if args.json:
        saida = resultados[0] if len(resultados) == 1 else resultados
        print(json.dumps(saida, indent=2, ensure_ascii=False))
    else:
        for r in resultados:
            imprimir(r, args.limiar)


if __name__ == "__main__":
    main()
