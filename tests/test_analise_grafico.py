import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import sympy as sp
from matplotlib.figure import Figure

from limites import parse_funcao, parse_ponto, resolver
from limites.analise import analisar, dominio, imagem
from limites.grafico import plotar


def _extremos(conjunto):
    partes = conjunto.args if isinstance(conjunto, sp.Union) else [conjunto]
    return [(float(p.start), float(p.end), p.left_open, p.right_open) for p in partes]


@pytest.mark.parametrize("f, sinal", [
    ("sqrt(x^2+x+1) - sqrt(x^2-x-1)", 1),
    ("sqrt(x^2-x-1) - sqrt(x^2+x+1)", -1),
])
def test_imagem_diferenca_de_raizes(f, sinal):
    expr = parse_funcao(f)
    obtido = sorted(_extremos(imagem(expr, dominio(expr))))
    menor, maior = (np.sqrt(10) - np.sqrt(2)) / 2, (np.sqrt(10) + np.sqrt(2)) / 2
    esperado = [(-1, menor, True, False), (1, maior, True, False)]
    if sinal < 0:
        esperado = [(-b, -a, dir_, esq) for a, b, esq, dir_ in esperado]
    for o, e in zip(obtido, sorted(esperado), strict=True):
        assert o[:2] == pytest.approx(e[:2])
        assert o[2:] == e[2:]


def test_imagem_aparece_no_texto():
    texto = analisar(parse_funcao("sqrt(x^2+x+1) - sqrt(x^2-x-1)")).imagem
    assert "não foi possível" not in texto and "∪" in texto


def _plotar(f, a):
    expr, ponto = parse_funcao(f), parse_ponto(a)
    fig = Figure()
    ax = fig.add_subplot(111)
    plotar(fig, ax, expr, ponto, resolver(expr, ponto))
    xs, ys = (np.asarray(v, dtype=float) for v in ax.lines[0].get_data())
    return ax, xs[np.isfinite(ys)], ys[np.isfinite(ys)]


@pytest.mark.parametrize("a", ["inf", "-inf"])
def test_grafico_no_infinito_mostra_os_dois_ramos(a):
    ax, xs, ys = _plotar("sqrt(x^2+x+1) - sqrt(x^2-x-1)", a)
    assert xs.min() < -10 and xs.max() > 10
    y0, y1 = ax.get_ylim()
    assert y0 < ys.min() and y1 > ys.max()     # nenhum ramo fica cortado


def test_grafico_outro_lado_explosivo_nao_achata_a_curva():
    ax, _, _ = _plotar("exp(-x)", "inf")
    assert ax.get_ylim()[1] < 10


def test_grafico_ramo_com_assintota_continua_visivel():
    ax, _, _ = _plotar("(1 + 2/x)^(3x)", "inf")
    esquerdo = (1 - 2 / 20) ** (-60)            # f(-20)
    assert ax.get_ylim()[1] > esquerdo


@pytest.mark.parametrize("f, dentro, fora", [
    ("(1 + 2/x)^(3x)", [-3, 1], [-2, -1, 0]),
    ("sqrt(x - 1)", [1, 2], [0]),               # ponta válida continua fechada
])
def test_dominio_nas_pontas(f, dentro, fora):
    d = dominio(parse_funcao(f))
    assert all(d.contains(v) == sp.true for v in dentro)
    assert all(d.contains(v) == sp.false for v in fora)


def test_imagem_racional_simplificada():
    expr = parse_funcao("(3x^2 + 1)/(2x^2 - x)")
    obtido = imagem(expr, dominio(expr))
    r = 2 * sp.sqrt(7)
    assert obtido == sp.Union(sp.Interval(-sp.oo, -4 - r), sp.Interval(-4 + r, sp.oo))
    assert len(analisar(expr).imagem) < 60


def _plotar_com_analise(f, a):
    expr, ponto = parse_funcao(f), parse_ponto(a)
    fig = Figure()
    ax = fig.add_subplot(111)
    plotar(fig, ax, expr, ponto, resolver(expr, ponto), analisar(expr))
    return ax


def _marcadores(ax, rotulo):
    return [l for l in ax.lines if l.get_label() == rotulo]


def test_sem_raizes_quando_solveset_da_vazio():
    assert analisar(parse_funcao("3/(sqrt(1+3/x)+1)")).raizes == []


def test_ponto_fora_do_dominio_nao_vira_raiz():
    # numpy faz 3/0 = inf e 3/(inf+1) = 0: x = 0 parecia raiz, mas f(0) não existe
    from limites.analise import raizes_numericas
    expr = parse_funcao("3/(sqrt(1+3/x)+1)")
    xs = np.linspace(-30, 30, 12001)
    import sympy as _sp
    f = _sp.lambdify(parse_funcao("x"), expr, modules="numpy")
    with np.errstate(all="ignore"):
        ys = np.asarray(f(xs), dtype=complex)
    ys = np.where(np.abs(ys.imag) < 1e-12, ys.real, np.nan).astype(float)
    assert raizes_numericas(expr, xs, ys) == []


def test_grafico_marca_pontas_do_dominio():
    ax = _plotar_com_analise("3/(sqrt(1+3/x)+1)", "inf")
    assert not _marcadores(ax, "raízes (f = 0)")
    fechadas = _marcadores(ax, "ponta do domínio (pertence)")
    abertas = _marcadores(ax, "limite lateral (não pertence)")
    assert len(fechadas) == 1 and len(abertas) == 1
    assert fechadas[0].get_xydata().tolist() == [[-3.0, 3.0]]
    assert abertas[0].get_xydata().tolist() == [[0.0, 0.0]]
    assert abertas[0].get_markerfacecolor() == "none"
    # a curva não passa por x = 0
    xs, ys = (np.asarray(v, dtype=float) for v in ax.lines[0].get_data())
    assert not np.any(np.isfinite(ys[np.abs(xs) < 1e-9]))
