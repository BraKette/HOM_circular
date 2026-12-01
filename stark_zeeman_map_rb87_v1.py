"""
Carte de Stark/Zeeman pour Rb87 avec pairinteraction (v2.5)
=============================================================

Pipeline en deux temps :

  Étape A (peu coûteuse, faite pour TOUS les états propres) :
    - construction de la base et diagonalisation dans les champs E,B
    - extraction, pour chaque état propre, du n dominant (ket canonique de poids maximal).

  Étape B (plus coûteuse, faite UNIQUEMENT pour un n0 choisi) :
    - pour les états dont le n dominant vaut n0 : extraction du (m_l, m_s)
      dominant par projection sur la base découplée |l,m_l> x |1/2,m_s>
      via les coefficients de Clebsch-Gordan (forme fermée pour l (x) 1/2) ;
    - regroupement par (m_l, m_s), tri par énergie croissante, puis
      attribution du label mu de -(n0-|m_l|-1) à (n0-|m_l|-1) par pas de 2 ("nombre quantique parabolique")
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import pandas as pd
import matplotlib.pyplot as plt

import pairinteraction.real as pi
import os
import pickle

from dipole_interaction import (
    selected_dipoles,
    pair_hamiltonian,
    pair_interaction_energy,
    evolve,
    resonance_table,
    detuning_and_mat_element,
)

SPECIES = "Rb"          # Rb87 (SQDT, structure hyperfine négligée)
ENERGY_UNIT = "GHz"      # unité utilisée pour les énergies (GHz, 1/cm, ...)
DIAMAGNETISM = True      # inclure le terme diamagnétique (recommandé à n0 élevé)



def build_result_filename(
    n0: int,
    e_field_vec,
    b_field_vec,
) -> str:
    """Construit un nom de fichier encodant tous les paramètres physiques
    nécessaires pour identifier sans ambiguïté un résultat déjà calculé."""
    ex, ey, ez = e_field_vec
    bx, by, bz = b_field_vec
    return (
        f"starkzeeman_n0-{n0}_"
        f"E-{ex:.2f}-{ey:.2f}-{ez:.2f}Vcm_"
        f"B-{bx:.2f}-{by:.2f}-{bz:.2f}G.pkl"
    )

# =====================================================================
# 2) CONSTRUCTION DE LA BASE ET DIAGONALISATION
# =====================================================================

def build_diagonalized_system(
    species: str,
    n_min: int,
    n_max: int,
    l_min: int,
    l_max: int,
    mj_min: int,
    mj_max: int,
    e_field_vec,
    b_field_vec,
    diamagnetism: bool,
) -> "pi.SystemAtom":
    """Construit la base sur [n_min, n_max] et diagonalise le système dans
    les champs E et B alignés selon z."""

    if pi.Database.get_global_database() is None:
        pi.Database.initialize_global_database(download_missing=True)

    basis = pi.BasisAtom(
        species,
        n=(n_min, n_max),
        l=(l_min, l_max),
        m=(mj_min, mj_max)
    )
    print(f"Taille de la base : {basis.number_of_kets} kets")

    system = (
        pi.SystemAtom(basis)
        .set_electric_field(e_field_vec, unit="V/cm")
        .set_magnetic_field(b_field_vec, unit="G")
        .set_diamagnetism_enabled(diamagnetism)
    )

    pi.diagonalize([system], diagonalizer="lapacke_evd", sort_by_energy=True)
    return system, basis


# =====================================================================
# 3) CLEBSCH-GORDAN POUR l (x) 1/2  (forme fermée, addition d'un spin 1/2)
# =====================================================================

def cg2_l_half(l: float, j: float, mj: float, ms: float) -> float:
    """Retourne |<l, mj-ms ; 1/2, ms | l, 1/2 ; j, mj>|^2.

    Formule fermée standard pour le couplage d'un moment orbital l avec un
    spin 1/2 (voir p.ex. Sakurai, "Modern Quantum Mechanics").
    """
    if abs(j - (l + 0.5)) < 1e-6:
        num = (l + mj + 0.5) if ms > 0 else (l - mj + 0.5)
    elif l >= 1 and abs(j - (l - 0.5)) < 1e-6:
        num = (l - mj + 0.5) if ms > 0 else (l + mj + 0.5)
    else:
        return 0.0
    val = num / (2 * l + 1)
    return max(val, 0.0)  # garde-fou contre du bruit numérique négatif


# =====================================================================
# 4) DONNEES INTERMEDIAIRES REUTILISABLES ENTRE ETAPE A ET ETAPE B
# =====================================================================

@dataclass
class EigenstateData:
    """Regroupe tout ce qu'il faut pour classifier les états propres, afin
    de ne pas avoir à re-diagonaliser ni à rappeler get_eigenbasis()."""
    energies: np.ndarray          # (n_etats,)
    coeffs: "object"              # matrice creuse (n_kets, n_etats)
    n_arr: np.ndarray             # (n_kets,) n de chaque ket canonique
    l_arr: np.ndarray             # (n_kets,) l de chaque ket canonique
    j_arr: np.ndarray             # (n_kets,) j de chaque ket canonique
    m_arr: np.ndarray             # (n_kets,) m_j de chaque ket canonique

def compare_with(E_sel_to_compare, other_l_min, other_mj_min, selection_ml_min):
    infosbounds = f"New diagonalisation with N0 = {N0} +/- {DELTA_N}, L_MIN = N0 - {N0 - other_l_min} , MJ_MIN = {other_mj_min + 1/2} - 1/2"
    print(f"\nDiagonalisation with {infosbounds}")
    system, basis = build_diagonalized_system(
        SPECIES, N_MIN, N_MAX, other_l_min, L_MAX, other_mj_min, MJ_MAX,
        e_field_vec=E_field, b_field_vec=B_field, diamagnetism=DIAMAGNETISM,
    )

    print("\nPrepare eigenstates ...")
    data = prepare_eigenstate_data(system, basis, ENERGY_UNIT)

    print("\n --- Étape A : n dominant pour TOUS les états propres ---")
    df_n = classify_n_dominant(data)
    print("Valeurs de n dominant trouvées :", [int(x) for x in sorted(df_n["n_dom"].unique())])

    print(f"\n --- Étape B : (m_l, m_s) dominants + label mu, UNIQUEMENT pour N0 = {N0} ---")
    df_labeled = classify_ml_ms_and_mu(data, df_n, N0)
    print(f"\n{len(df_labeled)} état(s) avec n dominant = {N0}, labellisés en mu")
    
    df_labeled_selection = select_manifold(df_labeled, selection_ml_min)
    E_sel_Lmin_new  = df_labeled_selection["energy"].to_numpy()

    print(np.max(np.abs(E_sel_to_compare - E_sel_Lmin_new)) * 1e3, "MHz")


# ---------- CG vectorisé (même convention que cg_l_half) ----------
def cg_l_half_vec(l, j, mj, ms):
    up = np.isclose(j, l + 0.5)
    if ms > 0:
        num = np.where(up, l + mj + 0.5, l - mj + 0.5)
    else:
        num = np.where(up, l - mj + 0.5, l + mj + 0.5)
    val = np.sqrt(np.clip(num / (2 * l + 1), 0.0, None))
    sign = np.where((~up) & (ms > 0), -1.0, 1.0)
    return sign * val


def _indicator(labels: np.ndarray):
    """Matrice creuse (n_groupes, n_items) d'indicatrice + valeurs uniques des groupes."""
    uniq, inv = np.unique(labels, axis=0, return_inverse=True)
    inv = inv.ravel()
    G = sp.csr_matrix(
        (np.ones(len(inv)), (inv, np.arange(len(inv)))),
        shape=(len(uniq), len(inv)),
    )
    return G, uniq


def build_decoupled_transform(data):
    """T[d, i] = <n,l,m_l,m_s | n,l,j,m_j>_i (CG signé), d indexe les kets
    découplés (n,l,m_l,m_s) triés lexicographiquement. Retourne (T, keys)."""
    n, l, j, mj = data.n_arr, data.l_arr, data.j_arr, data.m_arr
    idx = np.arange(len(n))
    keys, cols, vals = [], [], []
    for ms in (0.5, -0.5):
        cg = cg_l_half_vec(l, j, mj, ms)
        m = cg != 0.0
        keys.append(np.column_stack([n, l, mj - ms, np.full_like(n, ms)])[m])
        cols.append(idx[m])
        vals.append(cg[m])
    keys = np.vstack(keys)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    T = sp.csr_matrix(
        (np.concatenate(vals), (inv.ravel(), np.concatenate(cols))),
        shape=(len(uniq), len(n)),
    )
    return T, uniq


def grouped_weights(C, G, T=None, chunk=500):
    """Poids par groupe et par état propre : G @ |T @ C|^2 (dense, (n_groupes, n_etats)).
    Traité par blocs de colonnes pour borner la mémoire."""
    out = np.empty((G.shape[0], C.shape[1]))
    for s in range(0, C.shape[1], chunk):
        blk = C[:, s:s + chunk]
        if T is not None:
            blk = T @ blk
        out[:, s:s + chunk] = (G @ blk.power(2)).toarray()
    return out

def prepare_eigenstate_data(system: "pi.SystemAtom", basis: "pi.BasisAtom", energy_unit: str) -> EigenstateData:
    eigenbasis = system.get_eigenbasis()
    eigenenergies = np.asarray(system.get_eigenenergies(unit=energy_unit))
    # coeffs = eigenbasis.get_coefficients()   # (n_kets, n_etats) coeffs[i,j] => i-th eigen-ket, j-th coeff sur la base de states (n,l,j,m_j)
    coeffs = sp.csc_matrix(eigenbasis.get_coefficients())
    kets = basis.kets                   # kets canoniques, base d'origine, même ordre que eigenbasis rows normalement (?)

    return EigenstateData(
        energies=eigenenergies,
        coeffs=coeffs,
        n_arr=np.array([k.n for k in kets], dtype=float),
        l_arr=np.array([k.l for k in kets], dtype=float),
        j_arr=np.array([k.j for k in kets], dtype=float),
        m_arr=np.array([k.m for k in kets], dtype=float),
    )


def classify_n_dominant(data: EigenstateData) -> pd.DataFrame:
    G_n, n_vals = _indicator(data.n_arr)

    Wn = grouped_weights(data.coeffs, G_n)        # (n_valeurs, n_etats)

    return pd.DataFrame(dict(
        state_index=np.arange(Wn.shape[1]),
        energy=data.energies,
        n_dom=n_vals[Wn.argmax(axis=0)].astype(int),
        w_n_dom=Wn.max(axis=0),
    ))

def classify_ml_ms_and_mu(data, df_n, n0):
    sub = df_n[df_n["n_dom"] == n0].copy()
    if sub.empty:
        raise ValueError(f"Aucun état avec n dominant = {n0}.")

    T, dec_keys = build_decoupled_transform(data)
    G_lm, lm_vals = _indicator(dec_keys[:, 2:4])     # groupes (m_l, m_s)

    cols = sub["state_index"].to_numpy(dtype=int)
    W = grouped_weights(data.coeffs[:, cols], G_lm, T)   # (n_groupes, n_etats_n0)

    best = W.argmax(axis=0)
    sub["ml_dom"] = lm_vals[best, 0]
    sub["ms_dom"] = lm_vals[best, 1]
    sub["overlap_ml_ms"] = W.max(axis=0) / W.sum(axis=0)

    # --- regroupement par (m_l, m_s) [n0 est fixe ici] et attribution de mu ---
    groups = []
    for (ml_val, ms_val), group in sub.groupby(["ml_dom", "ms_dom"]):
        group = group.sort_values("energy").reset_index(drop=True)

        expected_k = n0 - abs(ml_val)      # nombre d'états attendus
        mu_theory = np.arange(-(expected_k - 1), expected_k, 2, dtype=int)

        k = len(group)
        if k != expected_k:
            print(
                f"[avertissement] m_l={ml_val:g}, m_s={ms_val:g} : "
                f"{k} état(s) trouvé(s) au lieu de {expected_k:g} attendu(s)."
            )
        mu_vals = mu_theory[:k] if k <= len(mu_theory) else np.append(
            mu_theory, [np.nan] * (k - len(mu_theory))  # assign mu values and NaN to extra (m_l, m_s)
        )
        group["mu"] = mu_vals
        groups.append(group)

    return pd.concat(groups, ignore_index=True)

def select_manifold(df_labeled, ml_min):
    sel = df_labeled[df_labeled["ml_dom"] >= ml_min].copy()
    return sel.sort_values("energy").reset_index(drop=True)


def find_state(df_sel, mu, ml, ms):
    m = (
        (df_sel["mu"] == mu)
        & np.isclose(df_sel["ml_dom"], ml)
        & np.isclose(df_sel["ms_dom"], ms)
    )
    idx = np.flatnonzero(m.to_numpy())
    if len(idx) != 1:
        raise ValueError(f"{len(idx)} état(s) pour (mu={mu}, m_l={ml}, m_s={ms})")
    return int(idx[0])

def find_product_pair_state(df_sel, mu1, ml1, ms1, mu2, ml2, ms2):
    """ Returns indice of product state | mu1, ml1, ms1 >x| mu2, ml2, ms2 > in basis formed by state of df_sel
    """
    k = len(df_sel["energy"])
    i1 = find_state(df_sel, mu1, ml1, ms1)
    i2 = find_state(df_sel, mu2, ml2, ms2)
    return i1 * k + i2
########################
#           DISPLAY
########################

def plot_energy_map(df_labeled: pd.DataFrame, n0: int, energy_unit: str, annotate: bool = True):
    fig, ax = plt.subplots(figsize=(11, 7))

    sc = ax.scatter(
        df_labeled["ml_dom"], df_labeled["energy"] - E_ref,
        c=df_labeled["overlap_ml_ms"], cmap="viridis", vmin=0.0, vmax=1.0,
        marker="_", s=260, linewidths=2.8,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(r"overlap $m_l$ , $m_s$")

    if annotate:
        for _, row in df_labeled.iterrows():
            label = f"$\\mu$={int(row['mu'])}" if not np.isnan(row["mu"]) else "$\\mu$=?"
            label = f"{label}\n $m_s$ dom = {row['ms_dom']}"
            ax.annotate(
                label,
                (row["ml_dom"], row["energy"] - E_ref),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=7,
                rotation=10,
            )

    x_lim_inf = (n0 - 1) + 1 - 6
    ax.set_xlim(x_lim_inf, (n0 - 1) + 1)
    ylim = 2.0 if ENERGY_UNIT=="GHz" else 2000.0
    ax.set_ylim(-ylim, ylim)
    ax.set_xticks(range(x_lim_inf, n0, 1))
    ax.set_xlabel(r"$m_l$")
    ax.set_ylabel(f"Énergie ({energy_unit})")
    ax.set_title(
        f"Diagramme de Stark/Zeeman — Rb87, n₀={n0}\n"
        f"E={E_field} V/cm, B=[{', '.join(f'{b:.2f}' for b in B_field)}] G"
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()

def cg_l_half(l: float, j: float, mj: float, ms: float) -> float:
    """Retourne <l, mj-ms ; 1/2, ms | l, 1/2 ; j, mj> (coefficient signé,
    convention Condon-Shortley), pour le couplage d'un l avec un spin 1/2.
    """
    if abs(j - (l + 0.5)) < 1e-6:
        val = (l + mj + 0.5) / (2 * l + 1) if ms > 0 else (l - mj + 0.5) / (2 * l + 1)
        return float(np.sqrt(max(val, 0.0)))
    elif l >= 1 and abs(j - (l - 0.5)) < 1e-6:
        val_minus = (l - mj + 0.5) / (2 * l + 1)  # ms > 0
        val_plus = (l + mj + 0.5) / (2 * l + 1)   # ms < 0
        if ms > 0:
            return -float(np.sqrt(max(val_minus, 0.0)))
        else:
            return float(np.sqrt(max(val_plus, 0.0)))
    else:
        return 0.0


def build_tomography_matrix_ls(data, basis, df_selection, threshold=1e-3):
    T, keys = build_decoupled_transform(data)
    cols = df_selection["state_index"].astype(int).to_numpy()
    prob = (T @ data.coeffs[:, cols]).power(2).toarray()
    keep = np.nonzero(prob.max(axis=1) > threshold)[0]
    if len(keep) == 0:
        raise ValueError(f"Aucun ket ne dépasse threshold={threshold}.")
    row_labels = [f"|{n:g},{l:g},1/2,\n{ml:g},{ms:g}>" for n, l, ml, ms in keys[keep]]
    col_labels = [
        f"n={int(r.n_dom)},$\\mu$={r.mu:g}\n$m_l$={r.ml_dom:g},$m_s$={r.ms_dom:g}"
        for _, r in df_selection.iterrows()
    ]
    return pd.DataFrame(prob[keep], index=row_labels, columns=col_labels)

def plot_tomography_matrix(
    matrix_df: pd.DataFrame,
    cmap: str = "viridis",
    annotate_threshold: float = 0.03,
):
    """Colormap 2D : abscisse = états (n,mu,m_l,m_s), ordonnée = kets
    canoniques (n,l,j,m_j), couleur = |c|^2."""

    vals = matrix_df.to_numpy()
    n_rows, n_cols = vals.shape

    fig, ax = plt.subplots(figsize=(0.9 * n_cols + 3, 0.35 * n_rows + 2))
    im = ax.imshow(vals, aspect="auto", cmap=cmap, vmin=0, vmax=1, origin="upper")

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(matrix_df.columns, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(matrix_df.index, fontsize=7)

    if annotate_threshold is not None:
        for i in range(n_rows):
            for j in range(n_cols):
                v = vals[i, j]
                if v >= annotate_threshold:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            fontsize=6, color="white" if v > 0.5 else "black")

    fig.colorbar(im, ax=ax, label=r"$|c|^2$", shrink=0.8)
    ax.set_title("Tomographie des états sélectionnés sur la base $|n,l,j,m_j\\rangle$")
    fig.tight_layout()
    plt.show()

# =====================================================================
# 8) EXECUTION
# =====================================================================

if __name__ == "__main__":
    N0 = 54                  # n principal que l'on veut étudier (étape B)
    DELTA_N = 3              # bornes en n de la base construite (étape A)
    N_MIN = N0 - DELTA_N               
    N_MAX = N0 + DELTA_N     

    L_MAX = N_MAX - 1
    L_MIN = N0 - 10
    
    MJ_MIN = L_MIN - 1/2
    MJ_MAX = L_MAX + 1/2
                            

    # État de référence circulaire pour Energy reference
    l0 = N0 - 1
    j0 = l0 + 0.5
    ket_ref = pi.KetAtom("Rb", n=N0, l=l0, j=j0, m=j0)
    E_ref = ket_ref.get_energy(unit=ENERGY_UNIT)

    print(f"E_ref = |{N0}, {l0}, {j0}, {j0}> = {E_ref:.8f} {ENERGY_UNIT}")

    magic_angle_deg = 54.74
    angle_B_F_field_deg = 0
    angle_B_F_field_deg = magic_angle_deg
    norm_F = 1.59 #V/cm
    norm_B = 14.0                    # Gauss
    B_z = norm_B*np.cos(np.deg2rad(angle_B_F_field_deg))
    B_x = norm_B*np.sin(np.deg2rad(angle_B_F_field_deg))
    E_field = [0.0, 0.0, norm_F]       # V/cm
    B_field = [B_x, 0.0, B_z]       # gauss

    # --- diagonalisation ---
    infosbounds = f"N0 = {N0} +/- {DELTA_N}, L_MIN = N0 - {N0 - L_MIN} , MJ_MIN = {MJ_MIN + 1/2} - 1/2"
    print(f"\nDiagonalisation with {infosbounds}")
    system, basis = build_diagonalized_system(
        SPECIES, N_MIN, N_MAX, L_MIN, L_MAX, MJ_MIN, MJ_MAX,
        e_field_vec=E_field, b_field_vec=B_field, diamagnetism=DIAMAGNETISM,
    )

    print("\nPrepare eigenstates ...")
    data = prepare_eigenstate_data(system, basis, ENERGY_UNIT)

    print("\n --- Étape A : n dominant pour TOUS les états propres ---")
    df_n = classify_n_dominant(data)
    print("Valeurs de n dominant trouvées :", sorted(df_n["n_dom"].unique()))

    print(f"\n --- Étape B : (m_l, m_s) dominants + label mu, UNIQUEMENT pour N0 = {N0} ---")
    df_labeled = classify_ml_ms_and_mu(data, df_n, N0)
    print(f"\n{len(df_labeled)} état(s) avec n dominant = {N0}, labellisés en mu")

    # tip triangle, m_s = +1/2
    # selection_mu_ml_ms = [(0, N0 - 1, 0.5), \
    #                       (1, N0 - 2, 0.5), (-1, N0 - 2, 0.5),\
    #                         (2, N0 - 3, 0.5), (0, N0 - 3, 0.5), (-2, N0 - 3, 0.5)]
    
    # tip triangle, all m_s
    selection_mu_ml_ms = [(0, N0 - 1, 0.5), (0, N0 - 1, -0.5), \
                          (1, N0 - 2, 0.5), (1, N0 - 2, -0.5), (-1, N0 - 2, 0.5), (-1, N0 - 2, -0.5),\
                            (2, N0 - 3, 0.5), (2, N0 - 3, -0.5), (0, N0 - 3, 0.5), (0, N0 - 3, -0.5),(-2, N0 - 3, 0.5), (-2, N0 - 3, -0.5)]
    
    # lowest ladder, both m_s
    # selection_mu_ml_ms = [(0, N0 - 1, 0.5), (0, N0 - 1, -0.5), \
    #                           (-1, N0 - 2, 0.5), (-1, N0 - 2, -0.5),\
    #                             (-2, N0 - 3, 0.5), (-2, N0 - 3, -0.5)]
    ML_MIN_SEL = N0-5
    df_labeled_selection = select_manifold(df_labeled, ml_min=ML_MIN_SEL)

    # après chaque calcul, stocker pour la sélection (mu, m_l, m_s) :
    # E_sel_Lmin6  = df_labeled_selection["energy"].to_numpy()
    # compare_with(E_sel_Lmin6, N0-25, N0-25-1/2)

    print(f"\n{len(df_labeled_selection)} état(s) sélectionné(s) pour la tomographie")
    plot_energy_map(df_labeled_selection, N0, ENERGY_UNIT, annotate=True)
    # THRESHOLD_TOMOGRAPHY = 5e-2
    # df_labeled_selection = df_labeled_selection.sort_values(["ml_dom", "mu", "ms_dom"]).reset_index(drop=True)
    # tomo_matrix_ls = build_tomography_matrix_ls(data, basis, df_labeled_selection, threshold=THRESHOLD_TOMOGRAPHY)
    # plot_tomography_matrix(tomo_matrix_ls)

    ################################################
    #              INTERACTION
    ################################################
    R_UM, THETA_DEG = 15.7, angle_B_F_field_deg - magic_angle_deg          # distance et angle (axe interatomique / z)
    T_MAX_uS, N_T = 40.0, 40000

    k = len(df_labeled_selection)
    print(f"{k} états sélectionnés ML_MIN >= N0 - {N0 - ML_MIN_SEL} -> dimension de paire {k*k}")
    print(f"E={E_field} V/cm, B=[{', '.join(f'{b:.2f}' for b in B_field)}] G")

    labels = [f"mu={int(r.mu)}, m_l={r.ml_dom:g}, m_s={r.ms_dom:+g}" for _, r in df_labeled_selection.iterrows()]

    dips = selected_dipoles(data, basis, df_labeled_selection)
    for name, d in zip("xyz", dips):
        assert np.allclose(d, d.conj().T, atol=1e-8), f"d_{name} non hermitien : vérifier la convention de q"

    H = pair_hamiltonian(df_labeled_selection, dips, R_UM, THETA_DEG)
    assert np.allclose(H, H.conj().T, atol=1e-8)

    # état initial |a,a>, a = (mu=-1, m_l=N0-2, m_s=+1/2)
    ia = find_state(df_labeled_selection, mu=-1, ml=N0 - 2, ms=0.5)
    psi0 = np.zeros(k * k, dtype=complex)
    psi0[ia * k + ia] = 1.0

    print(resonance_table(df_labeled_selection, H, ia, labels))
    print(rf"For atoms d = {R_UM}µm, angle = {THETA_DEG:.2f}°")
    print(rf"Detuning, matrix element, real coupling and exchange freq between |1, 1> and |0,2> + |2, 0> :")
    prod_pair_state_1 = find_product_pair_state(df_labeled_selection, mu1=-1, ml1=N0-2, ms1 = +1/2,
                                           mu2=-1, ml2=N0-2, ms2 = +1/2) #|-1, -1>
    prod_pair_state_2 = find_product_pair_state(df_labeled_selection, mu1=0, ml1=N0-1, ms1 = +1/2,
                                           mu2=-2, ml2=N0-3, ms2 = +1/2) #|0, -2>
    res = detuning_and_mat_element(H, prod_pair_state_1, prod_pair_state_2)
    print(f"({', '.join(f'{x*1e3:.2f}' for x in res)}) kHz")
    for product_pair_state in (prod_pair_state_1, prod_pair_state_2):
        state_a, state_b = divmod(product_pair_state, k)
        interaction_energy = pair_interaction_energy(dips, state_a, state_b, R_UM, THETA_DEG)
        print(
            f"Décalage d'interaction de |{labels[state_a]}; {labels[state_b]}> : "
            f"{interaction_energy * 1e6:.2f} kHz"
        )


    times = np.linspace(0, T_MAX_uS, N_T)
    psi_t = evolve(H, psi0, times)
    pop_pair = (np.abs(psi_t) ** 2).reshape(N_T, k, k)
    pop_single = pop_pair.sum(axis=2)            # marginale de l'atome 1

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    axes[0].plot(times, pop_pair[:, ia, ia])
    axes[0].set_title(r"Population de $|a,a\rangle$")
    for j in range(k):
        if pop_single[:, j].max() > 0.02:        # n'afficher que les états réellement peuplés
            axes[1].plot(times, pop_single[:, j], label=labels[j])
    axes[1].set_title("Population par état (un atome)")
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.set_xlabel("t (us)")
        ax.set_ylabel("population")
    plt.tight_layout()
    plt.show()