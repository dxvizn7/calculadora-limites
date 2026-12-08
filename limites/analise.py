"""Domínio, imagem e raízes reais de f(x)."""
import threading
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import sympy as sp
from sympy.calculus.util import continuous_domain, function_range

from .parser import x
from .solver import _bonito

INDETERMINADO = "não foi possível determinar"


def _com_tempo(fn, segundos=6.0):
    """Roda fn() com limite de tempo (SymPy às vezes trava em funções difíceis)."""
    saida = {}

    def alvo():
        try:
            saida["v"] = fn()
        except Exception:
            pass

    t = threading.Thread(target=alvo, daemon=True)
    t.start()
    t.join(segundos)
    return saida.get("v")


def txt_conjunto(s) -> str:
    """Escreve um conjunto real em notação de intervalos: (−∞, 0) ∪ (0, +∞)."""
    if s is None:
        return INDETERMINADO
    if s == sp.S.Reals:
        return "ℝ"
    if s == sp.S.EmptySet:
        return "∅"
    if isinstance(s, sp.Union):
        return " ∪ ".join(txt_conjunto(p) for p in s.args)
    if isinstance(s, sp.Complement) and s.args[0] == sp.S.Reals and isinstance(s.args[1], sp.FiniteSet):
        return "ℝ − {" + ", ".join(_num(v) for v in sorted(s.args[1], key=float)) + "}"
    if isinstance(s, sp.Interval):
        a, b = s.start, s.end
        ini = "[" if not s.left_open else "("
        fim = "]" if not s.right_open else ")"
        return f"{ini}{_num(a)}, {_num(b)}{fim}"
    if isinstance(s, sp.FiniteSet):
        return "{" + ", ".join(_num(v) for v in sorted(s, key=float)) + "}"
    return _bonito(str(s))


def _num(v) -> str:
    if v == sp.oo:
        return "+∞"
    if v == -sp.oo:
        return "−∞"
    return _bonito(str(v)).replace("-", "−")


def dominio(expr):
    """Domínio real de f (conjunto SymPy) ou None."""
    d = _com_tempo(lambda: _sem_pontas_invalidas(expr, continuous_domain(expr, x, sp.S.Reals)))
    return d if isinstance(d, sp.Set) else None


def _sem_pontas_invalidas(expr, dom):
    """Abre as pontas onde f estoura (o SymPy mantém, p. ex., 0^(-6))."""
    partes = dom.args if isinstance(dom, sp.Union) else [dom]
    pontas = {v for p in partes if isinstance(p, sp.Interval) for v in (p.start, p.end)
              if v.is_finite and dom.contains(v) == sp.true}
    ruins = [v for v in pontas if expr.subs(x, v).has(sp.zoo, sp.nan, sp.oo, -sp.oo)]
    return dom - sp.FiniteSet(*ruins) if ruins else dom


def imagem(expr, dom):
    """Imagem de f sobre o domínio (conjunto SymPy) ou None."""
    if dom is None:
        return None
    r = _com_tempo(lambda: function_range(expr, x, dom))
    if not isinstance(r, sp.Set):
        r = _com_tempo(lambda: _imagem_monotona(expr, dom))
    if not isinstance(r, sp.Set):
        return None
    simples = _com_tempo(lambda: _simplificar(r))
    return r if simples is None else simples


def _simplificar(s):
    """Simplifica os extremos de um conjunto (o SymPy devolve expressões enormes)."""
    def valor(v):
        return v if v.is_infinite else sp.sqrtdenest(sp.simplify(v))

    if isinstance(s, sp.Union):
        return sp.Union(*[_simplificar(p) for p in s.args])
    if isinstance(s, sp.Interval):
        return sp.Interval(valor(s.start), valor(s.end), s.left_open, s.right_open)
    if isinstance(s, sp.FiniteSet):
        return sp.FiniteSet(*[valor(v) for v in s])
    return s


def _imagem_monotona(expr, dom):
    """Plano B: se f só cresce ou só decresce em cada intervalo do domínio,
    a imagem vai do valor (ou limite) numa ponta ao da outra. Senão, None.
    A monotonia é conferida por amostragem de f', até 1000 unidades da ponta.
    """
    partes = dom.args if isinstance(dom, sp.Union) else [dom]
    if not all(isinstance(p, sp.Interval) for p in partes):
        return None
    derivada = sp.lambdify(x, sp.diff(expr, x), modules="numpy")
    imagens = []
    for p in partes:
        with np.errstate(all="ignore"):
            d = np.asarray(derivada(_pontos_internos(p)), dtype=float)
        d = np.broadcast_to(d, (_AMOSTRAS,))
        if not np.all(np.isfinite(d)) or not (np.all(d > 0) or np.all(d < 0)):
            return None
        ini, ini_aberto = _valor_na_ponta(expr, p.start, p.left_open, "+")
        fim, fim_aberto = _valor_na_ponta(expr, p.end, p.right_open, "-")
        if d[0] < 0:
            ini, ini_aberto, fim, fim_aberto = fim, fim_aberto, ini, ini_aberto
        imagens.append(sp.Interval(ini, fim, ini_aberto, fim_aberto))
    return sp.Union(*imagens)


_AMOSTRAS = 400


def _pontos_internos(p):
    """Pontos dentro do intervalo, mais densos perto das pontas."""
    t = np.linspace(0, 1, _AMOSTRAS + 2)[1:-1]
    if p.start.is_finite and p.end.is_finite:
        a, b = float(p.start), float(p.end)
        return a + (b - a) * (1 - np.cos(np.pi * t)) / 2
    distancia = np.logspace(-6, 3, _AMOSTRAS)
    if p.start.is_finite:
        return float(p.start) + distancia
    if p.end.is_finite:
        return float(p.end) - distancia[::-1]
    return np.concatenate([-distancia[::-2], distancia[::2]])


def _valor_na_ponta(expr, ponta, aberta, lado):
    """(valor, aberto?) de f numa ponta: substituição se ela pertence ao domínio, senão limite."""
    if aberta or ponta.is_infinite:
        v, aberta = sp.limit(expr, x, ponta, lado), True
    else:
        v = sp.sqrtdenest(sp.simplify(expr.subs(x, ponta)))
    if v.is_extended_real is not True:
        raise ValueError("ponta sem valor real")
    return v, aberta


def raizes_exatas(expr) -> Optional[List[float]]:
    """Raízes reais quando o SymPy devolve um conjunto finito (senão None). Pode demorar."""
    exato = _com_tempo(lambda: sp.solveset(expr, x, sp.S.Reals), 4.0)
    if exato == sp.S.EmptySet:      # SymPy provou que não há raiz
        return []
    if not isinstance(exato, sp.FiniteSet):
        return None
    vals = []
    for v in exato:
        try:
            vals.append(float(sp.N(v)))
        except (TypeError, ValueError):
            pass
    return sorted(vals)


def raizes_numericas(expr, xs, ys) -> List[float]:
    """Raízes na janela amostrada: mudanças de sinal refinadas por bisseção (rápido)."""
    f = sp.lambdify(x, expr, modules="numpy")
    achadas: List[float] = []
    ok = np.isfinite(ys)
    for i in range(len(xs) - 1):
        if not (ok[i] and ok[i + 1]):
            continue
        if ys[i] == 0:
            # o numpy faz 3/0 = inf e 3/(inf + 1) = 0: confirma que f(xᵢ) existe e vale 0
            if _zero_de_verdade(expr, xs[i]):
                achadas.append(float(xs[i]))
        elif ys[i] * ys[i + 1] < 0 and abs(xs[i + 1] - xs[i]) < 0.05:  # ignora saltos/assíntotas
            lo, hi = float(xs[i]), float(xs[i + 1])
            try:
                with np.errstate(all="ignore"):
                    flo = float(f(lo))
                    for _ in range(60):
                        mid = (lo + hi) / 2
                        fm = float(f(mid))
                        if flo * fm <= 0:
                            hi = mid
                        else:
                            lo, flo = mid, fm
            except (TypeError, ValueError):
                continue
            achadas.append((lo + hi) / 2)
    return achadas


def _zero_de_verdade(expr, xi) -> bool:
    """f(xᵢ) existe e vale 0. Confere cada pedaço da expressão, porque até o SymPy
    faz 3/(zoo + 1) = 0 e "esconderia" a divisão por zero lá dentro."""
    xi = sp.nsimplify(float(xi))
    for sub in sp.preorder_traversal(expr):
        v = sub.subs(x, xi)
        if v.has(sp.zoo, sp.nan, sp.oo, -sp.oo) or v.is_extended_real is False:
            return False
    return expr.subs(x, xi).is_zero is True


def no_dominio(xs, dom) -> np.ndarray:
    """Máscara dos xs que pertencem ao domínio (tudo True se ele for desconhecido)."""
    if dom is None:
        return np.ones(xs.shape, dtype=bool)
    partes = dom.args if isinstance(dom, sp.Union) else [dom]
    if not all(isinstance(p, sp.Interval) for p in partes):
        return np.ones(xs.shape, dtype=bool)
    dentro = np.zeros(xs.shape, dtype=bool)
    for p in partes:
        a, b = float(p.start), float(p.end)
        esq = xs > a if p.left_open else xs >= a
        dir_ = xs < b if p.right_open else xs <= b
        dentro |= esq & dir_
    return dentro


@dataclass
class Ponta:
    """Ponta finita de um intervalo do domínio e o valor de f ali (ou o limite lateral)."""
    x: float
    y: float
    pertence: bool      # True: f(x) existe (bolinha fechada); False: só o limite (aberta)


def pontas_do_dominio(expr, dom) -> List[Ponta]:
    """Pontas finitas do domínio onde f (ou seu limite lateral) dá um número real."""
    if dom is None:
        return []
    partes = dom.args if isinstance(dom, sp.Union) else [dom]
    if not all(isinstance(p, sp.Interval) for p in partes):
        return []
    pontas = []
    for p in partes:
        for ponta, aberta, lado in ((p.start, p.left_open, "+"), (p.end, p.right_open, "-")):
            if not ponta.is_finite:
                continue
            v = _com_tempo(lambda: _valor_na_ponta(expr, ponta, aberta, lado), 3.0)
            if v is None or not v[0].is_finite:
                continue
            pontas.append(Ponta(float(ponta), float(sp.N(v[0])), not v[1]))
    return pontas


@dataclass
class Analise:
    dominio: str
    imagem: str
    raizes: Optional[List[float]]    # None -> usar busca numérica na janela do gráfico
    conjunto: Optional[sp.Set] = None    # domínio como conjunto SymPy (para o gráfico)
    pontas: Optional[List[Ponta]] = None


def analisar(expr) -> Analise:
    dom = dominio(expr)
    return Analise(txt_conjunto(dom), txt_conjunto(imagem(expr, dom)), raizes_exatas(expr),
                   dom, pontas_do_dominio(expr, dom))
