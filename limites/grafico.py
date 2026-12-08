"""Plotagem de f(x) ao redor do ponto a, destacando (a, L)."""
import numpy as np
import sympy as sp

from .analise import no_dominio, raizes_numericas
from .parser import x
from .solver import Resultado, txt_ponto

CORES = {
    "fundo": "#1b1b1b",
    "figura": "#242424",
    "texto": "#cccccc",
    "borda": "#555555",
    "curva": "#3b8ed0",
    "x_a": "#f39c12",
    "y_L": "#2ecc71",
    "ponto": "#e74c3c",
    "raiz": "#f1c40f",
}


def aplicar_estilo(fig, ax):
    fig.patch.set_facecolor(CORES["figura"])
    ax.set_facecolor(CORES["fundo"])
    ax.tick_params(colors=CORES["texto"])
    for s in ax.spines.values():
        s.set_color(CORES["borda"])


def _amostrar(expr, a):
    f = sp.lambdify(x, expr, modules="numpy")
    if a.is_finite:
        ac = float(sp.N(a))
        xs = np.linspace(ac - 4, ac + 4, 4001)
        xs = xs[np.abs(xs - ac) > 1e-9]
    else:
        ac = None
        xs = np.linspace(-30, 30, 12001)    # os dois lados, para ver todos os ramos

    with np.errstate(all="ignore"):
        ys = f(xs)
    ys = np.asarray(ys, dtype=complex if np.iscomplexobj(ys) else float)
    if np.iscomplexobj(ys):
        ys = np.where(np.abs(ys.imag) < 1e-12, ys.real, np.nan)
    ys = np.broadcast_to(ys, xs.shape).astype(float).copy()
    ys[~np.isfinite(ys)] = np.nan
    return xs, ys, ac


def _faixa(ys):
    validos = ys[np.isfinite(ys)]
    return np.percentile(validos, [3, 97]) if validos.size else None


def _faixa_no_infinito(xs, ys, a):
    """Faixa de y nos dois lados; se a curva explodir, enquadra só o lado de x → a."""
    lado = xs > 0 if a == sp.oo else xs < 0
    principal = _faixa(ys[lado])
    validos = ys[np.isfinite(ys)]
    if principal is None or validos.size == 0:
        return _faixa(ys)
    teto = max(1.0, *np.abs(principal))
    if np.abs(validos).max() > 10 * teto:
        # inclui ao menos o trecho distante do outro ramo, se ele couber na escala
        longe = ys[~lado & (np.abs(xs) >= 10) & np.isfinite(ys)]
        if longe.size and np.abs(longe).max() <= 3 * teto:
            return min(principal[0], longe.min()), max(principal[1], longe.max())
        return principal
    return validos.min(), validos.max()


def _limites_y(faixa, L):
    lo, hi = faixa if faixa is not None else (-1.0, 1.0)
    if L is not None:
        lo, hi = min(lo, L), max(hi, L)
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    m = 0.15 * (hi - lo)
    return lo - m, hi + m


def _marcar_raizes(ax, expr, xs, ys, y0, y1, analise):
    """Marca as raízes (f(x) = 0) visíveis com o valor de x escrito ao lado."""
    if analise is not None and analise.raizes is not None:
        raizes = [r for r in analise.raizes if xs.min() <= r <= xs.max()]
    else:
        raizes = raizes_numericas(expr, xs, ys)
    if not raizes or not (y0 < 0 < y1):
        return
    ax.plot(raizes, [0] * len(raizes), "D", ms=8, mfc=CORES["raiz"], mec="#ffffff", mew=1,
            zorder=6, ls="none", label="raízes (f = 0)")
    for r in raizes:
        ax.annotate(f"x = {r:.4g}", xy=(r, 0), xytext=(0, 12), textcoords="offset points",
                    ha="center", color=CORES["raiz"], fontsize=9, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc=CORES["fundo"], ec=CORES["raiz"], lw=0.8))


def _marcar_pontas(ax, pontas, xs, y0, y1, ac):
    """Pontas do domínio: bolinha fechada se f(x) existe, aberta se é só o limite lateral."""
    visiveis = [p for p in pontas or [] if xs.min() <= p.x <= xs.max() and y0 < p.y < y1
                and not (ac is not None and abs(p.x - ac) < 1e-9)]   # (a, L) já tem marcador
    for pertence, rotulo in ((True, "ponta do domínio (pertence)"),
                             (False, "limite lateral (não pertence)")):
        pts = [p for p in visiveis if p.pertence == pertence]
        if pts:
            ax.plot([p.x for p in pts], [p.y for p in pts], "o", ms=8, mew=2, ls="none",
                    mec=CORES["curva"], mfc=CORES["curva"] if pertence else "none",
                    zorder=6, label=rotulo)


def plotar(fig, ax, expr, a, res: Resultado, analise=None):
    """Desenha f(x), as retas tracejadas x = a e y = L e o ponto (a, L)."""
    ax.clear()
    aplicar_estilo(fig, ax)

    xs, ys, ac = _amostrar(expr, a)
    if analise is not None and analise.conjunto is not None:
        ys[~no_dominio(xs, analise.conjunto)] = np.nan   # ex.: o numpy faz 3/0 = inf
    L =float(sp.N(res.numerico)) if res.numerico is not None else None

    y0, y1 = _limites_y(_faixa(ys) if a.is_finite else _faixa_no_infinito(xs, ys, a), L)
    # quebra a curva em saltos/assíntotas para não ligar ramos diferentes
    salto = np.abs(np.diff(ys)) > (y1 - y0)
    ys[1:][salto] = np.nan
    if ac is not None:  # não ligar a curva por cima de x = a
        ys[np.argmin(np.abs(xs - ac))] = np.nan

    ax.plot(xs, ys, color=CORES["curva"], lw=2.2, label="f(x)")
    _marcar_raizes(ax, expr, xs, ys, y0, y1, analise)
    _marcar_pontas(ax, analise.pontas if analise is not None else None, xs, y0, y1, ac)

    if ac is not None:
        ax.axvline(ac, ls="--", color=CORES["x_a"], lw=1.3, label=f"x → {txt_ponto(a)}")
    if L is not None:
        ax.axhline(L, ls="--", color=CORES["y_L"], lw=1.3, label=f"f(x) → L = {L:.4g}")
        if ac is not None:
            ax.plot([ac], [L], "o", ms=11, mew=2.2, mec=CORES["ponto"], zorder=5,
                    mfc=CORES["curva"] if res.continuo else "none",
                    label="(a, L): contínua" if res.continuo else "(a, L): f(a) ≠ L ou indefinida")
            # setas de aproximação dos dois lados
            for lado in (-1, 1):
                xi = ac + lado * 1.2
                with np.errstate(all="ignore"):
                    yi = float(sp.N(expr.subs(x, xi))) if expr.subs(x, xi).is_real else None
                if yi is not None and y0 < yi < y1:
                    ax.annotate("", xy=(ac + lado * 0.25, L), xytext=(xi, yi),
                                arrowprops=dict(arrowstyle="->", color=CORES["texto"],
                                                lw=1, ls=":"))

    ax.set_ylim(y0, y1)
    ax.set_title(f"lim x → {txt_ponto(a)} f(x) = {res.texto.split('   ')[0]}", color="#eeeeee")
    ax.set_xlabel("x", color=CORES["texto"])
    ax.set_ylabel("f(x)", color=CORES["texto"])
    ax.grid(True, alpha=0.25)
    ax.legend(facecolor="#2a2a2a", edgecolor="#444444", labelcolor="#dddddd", fontsize=9,
              loc="best")
