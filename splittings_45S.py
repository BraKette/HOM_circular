"""
Énergie d'excitation de l'atome B vers |45S1/2, m_j=1/2> quand l'atome A est
préparé dans |54, mu> (mu = 0 : circulaire, mu = -1, mu = -2), au voisinage des
résonances de Förster |54mu ; 45S> <-> |53mu ; 45P>.

Grandeur tracée : y = E_psi - E_A(54mu) - E_45S(E_REF)
Couleur         : |<54mu ; 45S|psi>|^2, poids optique depuis |54mu ; g>

Loin de la résonance, les points suivent la raie 45S nue (tirets) ; près de la
résonance, ils anti-croisent avec la branche |53mu ; 45P> nue (pointillés).
"""
import io
from contextlib import redirect_stdout

import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
import pairinteraction.real as pi
from diamond_tomo_interactions import (prepare_eigenstate_data, classify_n_dominant,
                                       classify_ml_ms_and_mu, find_state)

SPECIES, UNIT = "Rb", "MHz"

# ---------------- paramètres ----------------
EZ_VALUES = np.linspace(1.58, 1.64, 130)   # V/cm, E // z
B_FIELD = [0.0, 0.0, 14.0]                # G
E_REF = 1.598      # V/cm : champ où l'on prend l'énergie de référence du 45S
R_UM = 8.2         # distance interatomique (µm)
ANGLE_DEG = 0.0    # angle entre l'axe interatomique et z
ORDER = 3          # ordre du développement multipolaire
WINDOW = 500.0     # MHz : demi-largeur de la fenêtre en énergie de la base de paires
WMIN = 1e-3        # poids |<54mu;45S|psi>|^2 minimal affiché
MS = 0.5

BASIS_A = dict(n=(52, 55), l=(45, 54), m=(48.5, 54.5))
BASIS_B = dict(n=(42, 48), l=(0, 6), m=(-2.5, 5.5))

KET_S = pi.KetAtom(SPECIES, n=45, l=0, j=0.5, m=0.5)
KET_P = pi.KetAtom(SPECIES, n=45, l=1, j=1.5, m=1.5)
KET_C54 = pi.KetAtom(SPECIES, n=54, l=53, j=53.5, m=53.5)
KET_C53 = pi.KetAtom(SPECIES, n=53, l=52, j=52.5, m=52.5)

# A1 -> A2 : transition de l'atome A ; spec ("ket", KetAtom) ou ("mu", (n0, mu, m_l))
# M : moment total conservé de la paire (atome A en A1 + atome B en 45S, m_j = 1/2)
FAMILIES = [
    dict(name=r"$\mu=0$", A1=("ket", KET_C54), A2=("ket", KET_C53),
         M=53.5 + 0.5),
    dict(name=r"$\mu=-1$", A1=("mu", (54, -1, 54 - 2)), A2=("mu", (53, -1, 53 - 2)),
         M=(54 - 2) + MS + 0.5),
    dict(name=r"$\mu=-2$", A1=("mu", (54, -2, 54 - 3)), A2=("mu", (53, -2, 53 - 3)),
         M=(54 - 3) + MS + 0.5),
]


# ---------------- outils ----------------
def make_atom(basis, Ez):
    return (pi.SystemAtom(basis)
            .set_electric_field([0.0, 0.0, Ez], unit="V/cm")
            .set_magnetic_field(list(B_FIELD), unit="G")
            .set_diamagnetism_enabled(True))


def find_ket_index(basis, ket):
    """Indice de ket dans basis.kets (comparaison de n, l, j, m)."""
    for i, k in enumerate(basis.kets):
        if (k.n == ket.n and k.l == ket.l
                and abs(k.j - ket.j) < 1e-6 and abs(k.m - ket.m) < 1e-6):
            return i
    raise ValueError(f"Ket (n={ket.n}, l={ket.l}, j={ket.j}, m={ket.m}) absent de la base.")


def eig_index_ket(system, basis, ket):
    """Indice de l'état propre de plus grand recouvrement avec un ket natif."""
    C = sp.csr_matrix(system.get_eigenbasis().get_coefficients())
    w = np.abs(C[find_ket_index(basis, ket), :].toarray().ravel()) ** 2
    return int(np.argmax(w))


class MuLabeler:
    """Retrouve l'indice de l'état propre labellisé (n0, mu, m_l, m_s) d'un SystemAtom.
    La classification n'est calculée qu'à la première demande."""

    def __init__(self, system, basis):
        self.system, self.basis = system, basis
        self.eig = np.asarray(system.get_eigenenergies(unit=UNIT))
        self.data = self.df_n = None
        self.labeled = {}

    def index(self, n0, mu, ml, ms=MS):
        if self.data is None:
            self.data = prepare_eigenstate_data(self.system, self.basis, UNIT)
            self.df_n = classify_n_dominant(self.data)
        if n0 not in self.labeled:
            with redirect_stdout(io.StringIO()):   # masque les avertissements des groupes tronqués
                self.labeled[n0] = classify_ml_ms_and_mu(self.data, self.df_n, n0)
        lab = self.labeled[n0]
        e = lab["energy"].iloc[find_state(lab, mu=mu, ml=ml, ms=ms)]
        return int(np.argmin(np.abs(self.eig - e)))


def pair_ket_energy(k):
    """Énergie d'un ket de paire en UNIT (tolère plusieurs noms d'API)."""
    if hasattr(k, "get_energy"):
        try:
            return float(k.get_energy(unit=UNIT))
        except TypeError:
            pass
    if hasattr(k, "energy"):
        return float(k.energy)
    raise AttributeError("Pas d'accès à l'énergie du ket de paire.")


def find_pair_ket_index(basis_pair, e_target, tol=1e-3):
    """Indice du ket de paire d'énergie e_target (UNIT)."""
    en = np.array([pair_ket_energy(k) for k in basis_pair.kets])
    d = np.abs(en - e_target)
    i = int(np.argmin(d))
    if d[i] > tol:
        raise ValueError(f"Aucun ket de paire à E={e_target:.4f} {UNIT} (écart min {d[i]:.3g}).")
    return i


# ---------------- calcul ----------------
def excitation_45S(families, Ez_values):
    """
    Retourne
      res[name][iE]  = (y, w1) pour les états propres de paire avec w1 > WMIN,
                       y = E_psi - E_A(54mu) - E_45S(E_REF)
      bare_s         = raie 45S nue (atome B seul, sans interaction), même référence
      bare_p[name]   = branche |53mu;45P> nue, même référence
    """
    if pi.Database.get_global_database() is None:
        pi.Database.initialize_global_database(download_missing=True)

    basisA = pi.BasisAtom(SPECIES, **BASIS_A)
    basisB = pi.BasisAtom(SPECIES, **BASIS_B)
    print(f"Base A : {basisA.number_of_kets} kets, base B : {basisB.number_of_kets} kets")

    atomsA = [make_atom(basisA, E) for E in Ez_values]
    atomsB = [make_atom(basisB, E) for E in Ez_values]
    atomB_ref = make_atom(basisB, E_REF)
    pi.diagonalize(atomsA + atomsB + [atomB_ref],
                   diagonalizer="lapacke_evd", sort_by_energy=True)

    e_ref = np.asarray(atomB_ref.get_eigenenergies(unit=UNIT))[
        eig_index_ket(atomB_ref, basisB, KET_S)]
    print(f"Référence : 45S1/2, m_j=1/2 à E = {E_REF} V/cm -> {e_ref:.3f} {UNIT}")

    bare_s = np.full(len(Ez_values), np.nan)
    bare_p = {f["name"]: np.full(len(Ez_values), np.nan) for f in families}
    jobs = []   # (nom, iE, système de paire, indice du ket |54mu;45S>, E_A(54mu))
    for iE, (atA, atB) in enumerate(zip(atomsA, atomsB)):
        eA = np.asarray(atA.get_eigenenergies(unit=UNIT))
        eB = np.asarray(atB.get_eigenenergies(unit=UNIT))
        ib_s = eig_index_ket(atB, basisB, KET_S)
        ib_p = eig_index_ket(atB, basisB, KET_P)
        labeler = MuLabeler(atA, basisA)
        bare_s[iE] = eB[ib_s] - e_ref       # 45S seul, Stark + Zeeman, sans interaction

        def idxA(spec):
            kind, val = spec
            return eig_index_ket(atA, basisA, val) if kind == "ket" else labeler.index(*val)

        for fam in families:
            ia1, ia2 = idxA(fam["A1"]), idxA(fam["A2"])
            e1 = eA[ia1] + eB[ib_s]                       # |54mu ; 45S>
            e2 = eA[ia2] + eB[ib_p]                       # |53mu ; 45P>
            bare_p[fam["name"]][iE] = e2 - eA[ia1] - e_ref

            bp = pi.BasisPair([atA, atB],
                              energy=(min(e1, e2) - WINDOW, max(e1, e2) + WINDOW),
                              energy_unit=UNIT, m=(fam["M"], fam["M"]))
            sysp = (pi.SystemPair(bp)
                    .set_distance(R_UM, angle_degree=ANGLE_DEG, unit="micrometer")
                    .set_interaction_order(ORDER))
            jobs.append((fam["name"], iE, sysp, find_pair_ket_index(bp, e1), eA[ia1]))

    pi.diagonalize([j[2] for j in jobs], diagonalizer="lapacke_evd", sort_by_energy=True)

    res = {f["name"]: [None] * len(Ez_values) for f in families}
    for name, iE, sysp, i1, eA1 in jobs:
        C = sp.csr_matrix(sysp.get_eigenbasis().get_coefficients())
        w1 = np.abs(C[i1, :].toarray().ravel()) ** 2
        e = np.asarray(sysp.get_eigenenergies(unit=UNIT))
        keep = w1 > WMIN
        res[name][iE] = (e[keep] - eA1 - e_ref, w1[keep])
    return res, bare_s, bare_p

def print_gaps(E, res, bare_s, Ez_values=EZ_VALUES, families=FAMILIES):
    """Lit dans les données tracées (res, bare_s du main) les écarts à la 45S nue,
    au point de grille le plus proche de E (V/cm) :
      pic - : point de plus grand poids sous la courbe noire
      pic + : point de plus grand poids au-dessus
    Retourne un tableau (len(families), 2) : (Delta_-, Delta_+) en UNIT."""
    iE = int(np.argmin(np.abs(np.asarray(Ez_values) - E)))
    gaps = np.full((len(families), 2), np.nan)
    print(f"\nE demandé = {E:.4f} V/cm -> point de grille E = {Ez_values[iE]:.4f} V/cm")
    for i, fam in enumerate(families):
        label = fam["name"].replace("$", "").replace("\\mu", "mu")
        y, w1 = res[fam["name"]][iE]
        d = y - bare_s[iE]                          # écart à la courbe noire
        txt = []
        for k, side in enumerate([d < 0, d >= 0]):
            if side.any():
                j = np.flatnonzero(side)[np.argmax(w1[side])]
                gaps[i, k] = d[j]
                txt.append(f"{d[j]:+9.3f} {UNIT} (poids {w1[j]:.3f})")
            else:
                txt.append(f"{'aucun':>9}")
        print(f"{label:<18} pic - : {txt[0]}   pic + : {txt[1]}")
    return gaps
# ---------------- tracé ----------------
if __name__ == "__main__":
    res, bare_s, bare_p = excitation_45S(FAMILIES, EZ_VALUES)

    print_gaps(1.6138, res, bare_s)

    MARKERS = ["o", "s", "^"]
    COLORS = ["tab:red", "tab:orange", "tab:purple"]
    norm = plt.matplotlib.colors.LogNorm(vmin=WMIN, vmax=1.0)

    fig, ax = plt.subplots(figsize=(10, 6))

    # 45S seul, sans interaction
    ax.plot(EZ_VALUES, bare_s, "k-", lw=2, zorder=2,
            label=r"$|45S_{1/2},\,m_j=\frac{1}{2}\rangle$ seul (sans interaction)")

    for fam, mk, col in zip(FAMILIES, MARKERS, COLORS):
        name = fam["name"]
        # branche |53mu;45P> nue, vue depuis |54mu> : guide de la résonance de Förster
        ax.plot(EZ_VALUES, bare_p[name], ls=":", lw=1.5, color=col, zorder=2,
                label=rf"$|53${name}$;45P_{{3/2}}\rangle$ (no interaction)")

        xs, ys, cs = [], [], []
        for iE, E in enumerate(EZ_VALUES):
            y, w1 = res[name][iE]
            xs += [E] * len(y); ys += list(y); cs += list(w1)
        o = np.argsort(cs)   # points les plus brillants au-dessus
        sc = ax.scatter(np.array(xs)[o], np.array(ys)[o], c=np.array(cs)[o],
                        cmap="viridis", norm=norm, s=30, marker=mk,
                        edgecolor=col, linewidths=0.6, zorder=3,
                        label=f"Pics $|54${name}, $45S\\rangle $")
    ax.axvline(x=1.598, color='red', linestyle='--', linewidth=1.5)
    ax.axvline(x=1.613, color='fuchsia', linestyle='--', linewidth=1.5)
    # ax.axvline(x=1.615, color='red', linestyle='--', linewidth=1.5)

    fig.colorbar(sc, ax=ax, pad=0.02).set_label(r"$|\langle 54\mu;45S|\psi\rangle|^2$")
    ax.set_xlabel("Champ électrique E (V/cm)")
    ax.set_ylabel(r"$E_\psi - E_A(54\mu) - E_{45S}(E_\mathrm{ref})$" + f" ({UNIT})")
    ax.set_title(f"Excitation 45S$_{{1/2}}$, $R = {R_UM}\\,\\mu$m, "
                 f"$B = {np.linalg.norm(B_FIELD):.1f}$ G, "
                 f"référence : 45S seul à $E = {E_REF}$ V/cm")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig("excitation_45S.pdf", bbox_inches="tight")
    plt.show()

    # Écarts mesurés à F = 1.615 V/cm (MHz) : lignes mu = 0, -1, -2 ; colonnes (pic -, pic +) :
    LS_45S_bare = 0.0
    measured = [[-6.7 + LS_45S_bare, 2.75 + LS_45S_bare],
                [-4.6 + LS_45S_bare, 3.8 + LS_45S_bare],
                [-4.0 + LS_45S_bare, 3.0 + LS_45S_bare]]

    # -------- résonance de Förster mu = -1 --------
    names = [f["name"] for f in FAMILIES]
    short = ["mu = 0", "mu = -1", "mu = -2"]

    # 1) zéro du défaut de Förster de mu = -1 (interpolation linéaire)
    d = bare_p[names[1]] - bare_s
    cross = np.flatnonzero(np.diff(np.signbit(d)))
    if cross.size == 0:
        raise ValueError("Pas de résonance mu = -1 dans la plage EZ_VALUES.")
    if cross.size > 1:
        print(f"Attention : {cross.size} croisements, je prends le premier.")
    i = cross[0]
    E_res = EZ_VALUES[i] - d[i] * (EZ_VALUES[i + 1] - EZ_VALUES[i]) / (d[i + 1] - d[i])

    # 2) recalcul exactement à ce champ
    res_r, bare_s_r, bare_p_r = excitation_45S(FAMILIES, np.array([E_res]))

    print(f"\n=== Résonance de Förster mu = -1 : E = {E_res:.3f} V/cm ===")
    gaps = print_gaps(E_res, res_r, bare_s_r, Ez_values=[E_res])

    # 3) splittings, défauts et couplage effectif
    print(f"\n{'famille':<10}{'Pic |+>':>12}{'Pic |->':>12}{'delta nu':>12}"
          f"{'delta fit':>12}{'C fit':>10}   (MHz)")
    for k, name in enumerate(names):
        dm, dp = gaps[k]
        delta = bare_p_r[name][0] - bare_s_r[0]
        print(f"{short[k]:<10}{dp:>12.3f}{dm:>12.3f}{delta:>12.3f}"
              f"{dp + dm:>12.3f}{np.sqrt(-dm * dp):>10.3f}")


    # 4) print latex pour copier-coller 
    print(r"""
    \begin{table}[ht]
        \centering
        \begin{tabular}{c|ccccc}
            \hline
            Famille & Pic $|+\rangle$ & Pic $|-\rangle$ & $\delta$ 
            & $\delta_{\mathrm{3Level}}$ & $C_{\mathrm{3Level}}$ (MHz) \\
            \hline
    """)

    for k, name in enumerate(names):
        dm, dp = gaps[k]
        delta = bare_p_r[name][0] - bare_s_r[0]

        print(
            f"        $\{short[k]}$ & "
            f"{dp:.3f} & "
            f"{dm:.3f} & "
            f"{delta:.3f} & "
            f"{dp + dm:.3f} & "
            f"{np.sqrt(-dm * dp):.3f} \\\\"
        )

    print(r"""        \hline
        \end{tabular}
        \caption{Valeurs des splittings et des défaults Förster.}
        \label{tab:resultats}
    \end{table}
    """)