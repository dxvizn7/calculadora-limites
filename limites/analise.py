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
    d = _com_tempo(lambda: continuous_domain(expr, x, sp.S.Reals))
    return d if isinstance(d, sp.Set) else None


def imagem(expr, dom):
    """Imagem de f sobre o domínio (conjunto SymPy) ou None."""
    if dom is None:
        return None
    r = _com_tempo(lambda: function_range(expr, x, dom))
    return r if isinstance(r, sp.Set) else None


def raizes_exatas(expr) -> Optional[List[float]]:
    """Raízes reais quando o SymPy devolve um conjunto finito (senão None). Pode demorar."""
    exato = _com_tempo(lambda: sp.solveset(expr, x, sp.S.Reals), 4.0)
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


@dataclass
class Analise:
    dominio: str
    imagem: str
    raizes: Optional[List[float]]    # None -> usar busca numérica na janela do gráfico


def analisar(expr) -> Analise:
    dom = dominio(expr)
    return Analise(txt_conjunto(dom), txt_conjunto(imagem(expr, dom)), raizes_exatas(expr))
