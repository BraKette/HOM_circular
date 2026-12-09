import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
import pairinteraction.real as pi
import io
from contextlib import redirect_stdout
from diamond_tomo_interactions import (prepare_eigenstate_data, classify_n_dominant,
                          classify_ml_ms_and_mu, find_state)

SPECIES, UNIT = "Rb", "MHz"

def find_ket_index(basis, ket):
    """Indice de `ket` dans basis.kets, par comparaison des nombres quantiques (n, l, j, m)."""
    for i, k in enumerate(basis.kets):
        if (k.n == ket.n and k.l == ket.l
                and abs(k.j - ket.j) < 1e-6 and abs(k.m - ket.m) < 1e-6):
            return i
    raise ValueError(
        f"Ket (n={ket.n}, l={ket.l}, j={ket.j}, m={ket.m}) absent de la base : "
        "vérifier n_range, l_range et la restriction en m."
    )

def track_kets(kets, n_range, l_range, Ez_values, B_field, diamagnetism=True):
    """Suit, en fonction de E (le long de z), l'énergie de l'état propre de plus
    grand recouvrement avec chaque ket de `kets`. Retourne (energies, overlaps)
    de shape (len(kets), len(Ez_values))."""
    if pi.Database.get_global_database() is None:
        pi.Database.initialize_global_database(download_missing=True)

    # B // z et E // z  =>  m_j conservé : on peut restreindre la base en m
    aligned = (abs(B_field[0]) < 1e-12) and (abs(B_field[1]) < 1e-12)
    kwargs = {}
    if aligned:
        ms = [k.m for k in kets]
        kwargs["m"] = (min(ms), max(ms))

    basis = pi.BasisAtom(SPECIES, n=n_range, l=l_range, **kwargs)
    print(f"Base : {basis.number_of_kets} kets")
    idx_kets = [find_ket_index(basis, k) for k in kets]

    systems = [
        pi.SystemAtom(basis)
        .set_electric_field([0.0, 0.0, E], unit="V/cm")
        .set_magnetic_field(list(B_field), unit="G")
        .set_diamagnetism_enabled(diamagnetism)
        for E in Ez_values
    ]
    pi.diagonalize(systems, diagonalizer="lapacke_evd", sort_by_energy=True)

    energies = np.zeros((len(kets), len(Ez_values)))
    overlaps = np.zeros_like(energies)
    for iE, system in enumerate(systems):
        C = sp.csr_matrix(system.get_eigenbasis().get_coefficients())
        eig = np.asarray(system.get_eigenenergies(unit=UNIT))
        for ik, ik_basis in enumerate(idx_kets):
            w = np.abs(C[ik_basis, :].toarray().ravel()) ** 2
            j = int(np.argmax(w))
            energies[ik, iE] = eig[j]
            overlaps[ik, iE] = w[j]
    return energies, overlaps



def track_mu_states(Ez_values, B_field, specs, n_range, l_range, m_range,
                    ms=0.5, diamagnetism=True):
    """specs : liste de (n0, mu, ml). Retourne un tableau (len(specs), len(Ez_values))
    des énergies des états labellisés (n0, mu, m_l, m_s) en fonction de E (// z)."""
    if pi.Database.get_global_database() is None:
        pi.Database.initialize_global_database(download_missing=True)

    aligned = abs(B_field[0]) < 1e-12 and abs(B_field[1]) < 1e-12
    kwargs = {"m": m_range} if aligned else {}
    basis = pi.BasisAtom(SPECIES, n=n_range, l=l_range, **kwargs)
    print(f"Base : {basis.number_of_kets} kets")

    systems = [
        pi.SystemAtom(basis)
        .set_electric_field([0.0, 0.0, E], unit="V/cm")
        .set_magnetic_field(list(B_field), unit="G")
        .set_diamagnetism_enabled(diamagnetism)
        for E in Ez_values
    ]
    pi.diagonalize(systems, diagonalizer="lapacke_evd", sort_by_energy=True)

    n0_list = sorted({s[0] for s in specs})
    out = np.full((len(specs), len(Ez_values)), np.nan)
    for iE, system in enumerate(systems):
        data = prepare_eigenstate_data(system, basis, UNIT)
        df_n = classify_n_dominant(data)
        labeled = {}
        for n0 in n0_list:
            with redirect_stdout(io.StringIO()):   # masque les avertissements des groupes tronqués
                labeled[n0] = classify_ml_ms_and_mu(data, df_n, n0)
        for isp, (n0, mu, ml) in enumerate(specs):
            try:
                i = find_state(labeled[n0], mu=mu, ml=ml, ms=ms)
                out[isp, iE] = labeled[n0]["energy"].iloc[i]
            except ValueError:
                pass   # état non identifié à ce E -> NaN (trou dans la courbe)
    return out


###################### Pair states with interaction #####################
def eig_index_native(system, basis, ket):
    """Indice de l'état propre de plus grand recouvrement avec un ket natif."""
    ik = find_ket_index(basis, ket)
    C = sp.csr_matrix(system.get_eigenbasis().get_coefficients())
    w = np.abs(C[ik, :].toarray().ravel()) ** 2
    return int(np.argmax(w))


def eig_index_mu(system, basis, labeled_cache, n0, mu, ml, ms=0.5):
    """Indice de l'état propre labellisé (n0, mu, ml, ms), retrouvé par son énergie."""
    if n0 not in labeled_cache:
        data = labeled_cache["_data"]
        df_n = labeled_cache["_df_n"]
        with redirect_stdout(io.StringIO()):
            labeled_cache[n0] = classify_ml_ms_and_mu(data, df_n, n0)
    lab = labeled_cache[n0]
    i = find_state(lab, mu=mu, ml=ml, ms=ms)
    e = lab["energy"].iloc[i]
    eig = np.asarray(system.get_eigenenergies(unit=UNIT))
    return int(np.argmin(np.abs(eig - e)))

def _pair_ket_energy(k):
    """Énergie d'un ket de paire, en UNIT (tolère plusieurs noms d'API)."""
    if hasattr(k, "get_energy"):
        try:
            return float(k.get_energy(unit=UNIT))
        except TypeError:
            pass
    if hasattr(k, "energy"):
        return float(k.energy)
    raise AttributeError(
        "Pas d'accès à l'énergie du ket de paire. Attributs disponibles : "
        + str([a for a in dir(k) if not a.startswith("_")]))


def find_pair_ket_index(basis_pair, e_target, tol=1e-3):
    """Indice du ket de paire dont l'énergie (UNIT) est égale à e_target."""
    en = np.array([_pair_ket_energy(k) for k in basis_pair.kets])
    d = np.abs(en - e_target)
    i = int(np.argmin(d))
    if d[i] > tol:
        raise ValueError(
            f"Aucun ket de paire à E={e_target:.4f} {UNIT} (écart min {d[i]:.3g}) : "
            "élargir `window`, ou vérifier M et les bases atomiques.")
    if np.sum(d < tol) > 1:
        print(f"Attention : {np.sum(d < tol)} kets de paire dégénérés à {e_target:.4f} {UNIT}")
    return i

def track_forster(families, Ez_values, B_field, R_um,
                  basisA_kw, basisB_kw, order=3, window=500.0,
                  wmin=1e-3, diamagnetism=True, angle_deg=0.0):
    """
    families : liste de dicts
        name : str
        A1, A2 : ("ket", KetAtom)  ou  ("mu", (n0, mu, ml))   (états de l'atome A)
        B1, B2 : KetAtom                                         (états de l'atome B)
        M      : moment total conservé de la paire
    Retourne res[name][iE] = (y, w1, w2) pour tous les états propres de la paire
    avec w1 + w2 > wmin, où y = E_eig - (E_{a2} + E_{b1})  (unité UNIT).
    """
    if pi.Database.get_global_database() is None:
        pi.Database.initialize_global_database(download_missing=True)

    basisA = pi.BasisAtom(SPECIES, **basisA_kw)
    basisB = pi.BasisAtom(SPECIES, **basisB_kw)
    print(f"Base A : {basisA.number_of_kets} kets, base B : {basisB.number_of_kets} kets")

    def make(basis):
        return [pi.SystemAtom(basis)
                .set_electric_field([0.0, 0.0, E], unit="V/cm")
                .set_magnetic_field(list(B_field), unit="G")
                .set_diamagnetism_enabled(diamagnetism)
                for E in Ez_values]

    atomsA, atomsB = make(basisA), make(basisB) # construit la base d'états Stark pour chaque ket initial, pour chaque E
    pi.diagonalize(atomsA + atomsB, diagonalizer="lapacke_evd", sort_by_energy=True)

    # ---- construction des systèmes de paire (un par famille et par E) ----
    jobs = []   # (famille, iE, système de paire, t1, t2, ref)
    for iE, (atA, atB) in enumerate(zip(atomsA, atomsB)):
        eA = np.asarray(atA.get_eigenenergies(unit=UNIT))
        eB = np.asarray(atB.get_eigenenergies(unit=UNIT))

        cache = {}
        data = prepare_eigenstate_data(atA, basisA, UNIT)
        cache["_data"], cache["_df_n"] = data, classify_n_dominant(data)

        def idxA(spec):
            kind, val = spec
            if kind == "ket":
                return eig_index_native(atA, basisA, val)
            n0, mu, ml = val
            return eig_index_mu(atA, basisA, cache, n0, mu, ml)

        for fam in families:
            ia1, ia2 = idxA(fam["A1"]), idxA(fam["A2"])
            ib1 = eig_index_native(atB, basisB, fam["B1"])
            ib2 = eig_index_native(atB, basisB, fam["B2"])
            e1, e2 = eA[ia1] + eB[ib1], eA[ia2] + eB[ib2] # pair energy
            ref = eA[ia2] + eB[ib1]

            M = fam["M"]
            bp = pi.BasisPair([atA, atB],
                              energy=(min(e1, e2) - window, max(e1, e2) + window),
                              energy_unit=UNIT, m=(M, M))
            t1 = np.zeros(bp.number_of_kets); t1[find_pair_ket_index(bp, e1)] = 1.0
            t2 = np.zeros(bp.number_of_kets); t2[find_pair_ket_index(bp, e2)] = 1.0

            sysp = (pi.SystemPair(bp)
                    .set_distance(R_um, angle_degree=angle_deg, unit="micrometer")
                    .set_interaction_order(order))
            jobs.append((fam["name"], iE, sysp, t1, t2, ref))

    pi.diagonalize([j[2] for j in jobs], diagonalizer="lapacke_evd", sort_by_energy=True)

    # ---- recouvrements ----
    res = {f["name"]: [None] * len(Ez_values) for f in families}
    for name, iE, sysp, t1, t2, ref in jobs:
        C = sp.csr_matrix(sysp.get_eigenbasis().get_coefficients())
        w1 = np.abs(C.T @ t1) ** 2
        w2 = np.abs(C.T @ t2) ** 2
        e = np.asarray(sysp.get_eigenenergies(unit=UNIT))
        keep = (w1 + w2) > wmin
        res[name][iE] = (e[keep] - ref, w1[keep], w2[keep])
    return res

#########################################################################""
if __name__ == "__main__":
    Ez_values = np.linspace(1.56, 1.65, 50)       # V/cm
    B_field = [0.0, 0.0, 14.0]                 # G  (ou [B_x, 0, B_z] pour l'angle magique)

    # ---------- Transition 1 : circulaire 54 -> 53 ----------
    ket_c54 = pi.KetAtom(SPECIES, n=54, l=53, j=53.5, m=53.5)
    ket_c53 = pi.KetAtom(SPECIES, n=53, l=52, j=52.5, m=52.5)
    E_c, W_c = track_kets(
        [ket_c54, ket_c53],
        n_range=(52, 55), l_range=(40, 54),     # l_min ~ n-14 : à ajuster
        Ez_values=Ez_values, B_field=B_field,
    )
    nu_circ = E_c[0] - E_c[1]                  # E(54) - E(53)

    # ---------- Transition 2 : 45S1/2 -> 45P3/2 ----------
    ket_s = pi.KetAtom(SPECIES, n=45, l=0, j=0.5, m=0.5)
    ket_p = pi.KetAtom(SPECIES, n=45, l=1, j=1.5, m=1.5)
    E_sp, W_sp = track_kets(
        [ket_s, ket_p],
        n_range=(42, 48), l_range=(0, 6),
        Ez_values=Ez_values, B_field=B_field,
    )
    nu_sp = E_sp[1] - E_sp[0]                  # E(45P) - E(45S)

    # ----------- Transition 3 et 4 : elliptique <-> elliptique
    MS = 0.5
    specs = [(54, -1, 54 - 2), (53, -1, 53 - 2),
            (54, -2, 54 - 3), (53, -2, 53 - 3)]

    E_mu = track_mu_states(
        Ez_values, B_field, specs,
        n_range=(52, 55), l_range=(45, 54), m_range=(48.5, 54.5),
        ms=MS,
    )
    nu_mu1 = E_mu[0] - E_mu[1]     # mu=-1, m_l = n-2
    nu_mu2 = E_mu[2] - E_mu[3]     # mu=-2, m_l = n-3


    # Origine : transition 45S1/2 -> 45P3/2 en champs (E = 0, B = 14G)
    nu0 = nu_sp[0]

    # Désaccords par rapport à cette origine
    dnu_circ = nu_circ - nu0
    dnu_sp = nu_sp - nu0


    # ---------- Tracé ----------
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(Ez_values, dnu_circ,
            label=r"$|54,C\rangle \leftrightarrow |53,C\rangle$")
    ax.plot(Ez_values, dnu_sp,
            label=r"$|45S_{1/2},\,m_j=\frac{1}{2}\rangle \leftrightarrow |45P_{3/2},\,m_j=\frac{3}{2}\rangle$")
    ax.set_ylabel(f"Énergie de transition − $\\nu_0$ ({UNIT})\n"
                r"($\nu_0$ : 45S$_{1/2}$ → 45P$_{3/2}$ en champ nul)")
    ax.plot(Ez_values, nu_mu1 - nu0, label=r"$|54,\mu=-1,m_l=n-2\rangle \leftrightarrow |53,\mu=-1,m_l=n'-2\rangle$")
    ax.plot(Ez_values, nu_mu2 - nu0, label=r"$|54,\mu=-2,m_l=n-3\rangle \leftrightarrow |53,\mu=-2,m_l=n'-3\rangle$")
    ax.axvline(x=1.595, color='red', linestyle='--', linewidth=2)



    # ---------- Paires de Förster : |54;45S> <-> |53;45P> ----------
    R_UM_FORSTER = 8.2
    ket_s = pi.KetAtom(SPECIES, n=45, l=0, j=0.5, m=0.5)
    ket_p = pi.KetAtom(SPECIES, n=45, l=1, j=1.5, m=1.5)

    families = [
        dict(name=r"$\mu=0$",
            A1=("ket", ket_c54), A2=("ket", ket_c53), B1=ket_s, B2=ket_p,
            M=53.5 + 0.5),
        dict(name=r"$\mu=-1$",
            A1=("mu", (54, -1, 54 - 2)), A2=("mu", (53, -1, 53 - 2)), B1=ket_s, B2=ket_p,
            M=(54 - 2) + 0.5 + 0.5),
        dict(name=r"$\mu=-2$",
            A1=("mu", (54, -2, 54 - 3)), A2=("mu", (53, -2, 53 - 3)), B1=ket_s, B2=ket_p,
            M=(54 - 3) + 0.5 + 0.5),
    ]

    res = track_forster(
        families, Ez_values, B_field, R_um=R_UM_FORSTER,
        basisA_kw=dict(n=(52, 55), l=(45, 54), m=(48.5, 54.5)),
        basisB_kw=dict(n=(42, 48), l=(0, 6), m=(-2.5, 5.5)),
        order=3, window=500.0, wmin=1e-3,
    )

    markers = {r"$\mu=0$": "o", r"$\mu=-1$": "s", r"$\mu=-2$": "^"}
    overlap_values = np.concatenate([
        w1 + w2
        for fam in families
        for _, w1, w2 in res[fam["name"]]
        if len(w1 + w2) > 0
    ])
    norm = plt.matplotlib.colors.LogNorm(
        vmin=float(overlap_values.min()),
        vmax=float(overlap_values.max()),
    )
    sc = None
    for fam in families:
        xs, ys, cs = [], [], []
        for iE, E in enumerate(Ez_values):
            y, w1, w2 = res[fam["name"]][iE]
            xs += [E] * len(y); ys += list(y - nu0); cs += list(w1 + w2)
        o = np.argsort(cs)
        xs, ys, cs = np.array(xs)[o], np.array(ys)[o], np.array(cs)[o]
        sc = ax.scatter(xs, ys, c=cs, cmap="viridis", norm=norm, s=30,
                        marker=markers[fam["name"]], edgecolor="k", linewidths=0.3,
                        zorder=3, label=f"paires de Förster, {fam['name']} ($R={R_UM_FORSTER}\\mu$m)")
    fig.colorbar(sc, ax=ax, pad=0.02).set_label(
        r"$|\langle 54\mu;45S|\psi\rangle|^2+|\langle 53\mu;45P|\psi\rangle|^2$")


    ax.set_xlabel("Champ électrique E (V/cm)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title(f"Transitions Rb, B = {np.linalg.norm(B_field):.1f} G")
    fig.tight_layout()
    fig.savefig("all_anti_crossing.pdf", bbox_inches="tight")
    plt.show()

    # Vérification du suivi : le recouvrement doit rester proche de 1
    print("Recouvrement min (circ 54, circ 53):", W_c.min(axis=1))
    print("Recouvrement min (45S, 45P)        :", W_sp.min(axis=1))