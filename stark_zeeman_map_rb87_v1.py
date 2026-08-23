"""
Carte de Stark/Zeeman pour Rb87 avec pairinteraction (v2.5)
=============================================================

Pipeline en deux temps :

  Étape A (peu coûteuse, faite pour TOUS les états propres) :
    - construction de la base et diagonalisation dans les champs E,B
      alignés selon z (m_j est alors conservé) ;
    - extraction, pour chaque état propre, de m_j (exactement conservé)
      et du n dominant (ket canonique de poids maximal).

  Étape B (plus coûteuse, faite UNIQUEMENT pour un n0 choisi) :
    - pour les états dont le n dominant vaut n0 : extraction du (m_l, m_s)
      dominant par projection sur la base découplée |l,m_l> x |1/2,m_s>
      via les coefficients de Clebsch-Gordan (forme fermée pour l (x) 1/2) ;
    - regroupement par (m_j, m_l), tri par énergie croissante, puis
      attribution du label mu de -(n0-|m_l|-1) à (n0-|m_l|-1) par pas de 2
      ("nombre quantique parabolique") ;
    - tracé de l'énergie en fonction de m_l (marker='_'), annoté "mu=...".

Dépendances : pip install pairinteraction numpy pandas matplotlib
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pairinteraction.real as pi
import os
import pickle

# =====================================================================
# 1) PARAMETRES UTILISATEUR — à adapter
# =====================================================================

SPECIES = "Rb"          # Rb87 (SQDT, structure hyperfine négligée)

N0 = 30                  # n principal que l'on veut étudier (étape B)
DELTA_N = 2              # bornes en n de la base construite (étape A)
N_MIN = N0 - DELTA_N               
N_MAX = N0 + DELTA_N     # -> doit englober N0 avec assez de marge pour
                         #    capturer le mélange induit par le champ E
L_MAX = N0 - 1           # l max pris en compte. Pour retrouver le manifold
                         # hydrogénoïde complet à n0, il faut l jusqu'à n0-1.
                         # NB : augmente vite la taille de la base -> le
                         # réduire si le calcul est trop long.

ENERGY_UNIT = "GHz"      # unité utilisée pour les énergies (GHz, 1/cm, ...)
# État de référence |n, l=n-1, j=l+1/2, m_j=j>
l0 = N0 - 1
j0 = l0 + 0.5
ket_ref = pi.KetAtom("Rb", n=N0, l=l0, j=j0, m=j0)
E_ref = ket_ref.get_energy(unit=ENERGY_UNIT)

print(f"E_ref = |{N0}, {l0}, {j0}, {j0}> = {E_ref:.8f} {ENERGY_UNIT}")

angle_B_field_deg = 54.7
norm_B = 14.0                    # Gauss
E_field = [0.0, 0.0, 2.06]       # V/cm
B_field = [norm_B*np.sin(np.deg2rad(angle_B_field_deg)), 0.0, norm_B*np.cos(np.deg2rad(angle_B_field_deg))]       # gauss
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
    l_max: int,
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
        l=(0, l_max),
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


def prepare_eigenstate_data(system: "pi.SystemAtom", basis: "pi.BasisAtom", energy_unit: str) -> EigenstateData:
    eigenbasis = system.get_eigenbasis()
    eigenenergies = np.asarray(system.get_eigenenergies(unit=energy_unit))
    coeffs = eigenbasis.get_coefficients()   # (n_kets, n_etats)
    kets = basis.kets                   # kets canoniques, base d'origine, même ordre que eigenbasis rows normalement (?)

    return EigenstateData(
        energies=eigenenergies,
        coeffs=coeffs,
        n_arr=np.array([k.n for k in kets], dtype=float),
        l_arr=np.array([k.l for k in kets], dtype=float),
        j_arr=np.array([k.j for k in kets], dtype=float),
        m_arr=np.array([k.m for k in kets], dtype=float),
    )


# =====================================================================
# 5) ETAPE A — classement rapide de TOUS les états propres par (m_j, n_dom)
# =====================================================================

def classify_n_dominant(data: EigenstateData) -> pd.DataFrame:
    """Pour chaque état propre : m_j (exactement conservé, lu sur le ket
    canonique dominant) et n dominant (ket canonique de poids maximal).

    NB : n_dom reste pertinent car les manifolds n
    successifs restent bien séparés en énergie.
    """
    n_states = data.coeffs.shape[1]
    records = []

    for j_idx in range(n_states):
        col = np.asarray(data.coeffs[:, j_idx].todense()).ravel()
        prob = np.abs(col) ** 2
        if prob.sum() <= 0:
            continue

        i_dom = int(np.argmax(prob)) # take the canonical ket |n,l,j,m_j> that has the max coeff => son n est très probablement le dominant
        records.append(dict(
            state_index=j_idx,
            energy=data.energies[j_idx],
            mj_dom=data.m_arr[i_dom],
            w_mj_dom=prob[i_dom],
            n_dom=int(round(data.n_arr[i_dom])),
        ))

    return pd.DataFrame.from_records(records)


# =====================================================================
# 6) ETAPE B — pour un n0 choisi uniquement : (m_l, m_s) dominants + mu
# =====================================================================

def classify_ml_ms_and_mu(data: EigenstateData, df_n: pd.DataFrame, n0: int) -> pd.DataFrame:
    """Restreint aux états dont n_dom == n0, calcule leur (m_l, m_s)
    dominant par projection Clebsch-Gordan, puis assigne le label mu."""

    sub = df_n[df_n["n_dom"] == n0].copy()
    if sub.empty:
        raise ValueError(
            f"Aucun état trouvé avec n dominant = {n0}. "
            "Vérifiez N_MIN/N_MAX/L_MAX, ou que n0 est bien couvert par la base."
        )

    ml_list, ms_list, overlap_list = [], [], []
    for _, row in sub.iterrows():
        j_idx = int(row["state_index"])

        col = np.asarray(data.coeffs[:, j_idx].todense()).ravel()
        prob = np.abs(col) ** 2
        total = prob.sum()

        # --- projection sur la base découplée |l,m_l> x |1/2,m_s> ---
        # m_j n'est plus conservé : chaque ket canonique i contributeur a
        # son propre m_j^(i) = data.m_arr[i]. Pour CE ket, seulement deux
        # candidats (m_l,m_s) sont possibles : (m_j^(i)-1/2, +1/2) et
        # (m_j^(i)+1/2, -1/2). On accumule le poids de chaque ket sur ces
        # deux candidats dans un dictionnaire couvrant TOUS les (m_l,m_s)
        # rencontrés dans le vecteur propre, puis on garde le maximum.
        idx_nonzero = np.nonzero(prob > 1e-10)[0]
        weights = defaultdict(float)
        for i in idx_nonzero:
            l_i, j_i, mj_i = data.l_arr[i], data.j_arr[i], data.m_arr[i]
            weights[(mj_i - 0.5, 0.5)] += prob[i] * cg2_l_half(l_i, j_i, mj_i, +0.5)
            weights[(mj_i + 0.5, -0.5)] += prob[i] * cg2_l_half(l_i, j_i, mj_i, -0.5)

        (ml_dom, ms_dom), w_dom = max(weights.items(), key=lambda kv: kv[1])

        ml_list.append(ml_dom)
        ms_list.append(ms_dom)
        overlap_list.append((w_dom / total) if total > 0 else np.nan)

    sub["ml_dom"] = ml_list
    sub["ms_dom"] = ms_list
    sub["overlap_ml_ms"] = overlap_list

    # --- regroupement par (m_l, m_s) [n0 est fixe ici] et attribution de mu ---
    # (m_j n'étant plus conservé, on ne peut/doit plus regrouper par m_j :
    # le regroupement pertinent, celui qui correspond au comptage théorique
    # n0-|m_l| d'états, est directement (m_l, m_s).)
    groups = []
    for (ml_val, ms_val), group in sub.groupby(["ml_dom", "ms_dom"]):
        group = group.sort_values("energy").reset_index(drop=True)

        expected_k = n0 - abs(ml_val)      # nombre d'états attendus
        mu_theory = np.arange(-(expected_k - 1), expected_k, 2, dtype=int)

        k = len(group)
        if k != expected_k:
            print(
                f"[avertissement] m_l={ml_val:g}, m_s={ms_val:g} : "
                f"{k} état(s) trouvé(s) au lieu de {expected_k:g} attendu(s) "
                "(base tronquée en n ou en l ? augmentez N_MIN/N_MAX/L_MAX)."
            )
        mu_vals = mu_theory[:k] if k <= len(mu_theory) else np.append(
            mu_theory, [np.nan] * (k - len(mu_theory))
        )
        group["mu"] = mu_vals
        groups.append(group)

    return pd.concat(groups, ignore_index=True)


# =====================================================================
# 7) TRACE — états propres d'un n0 donné
# =====================================================================

def plot_energy_map(df_labeled: pd.DataFrame, n0: int, energy_unit: str, annotate: bool = True):
    fig, ax = plt.subplots(figsize=(11, 7))

    sc = ax.scatter(
        df_labeled["ml_dom"], df_labeled["energy"] - E_ref,
        c=df_labeled["overlap_ml_ms"], cmap="viridis",
        marker="_", s=260, linewidths=2.8,
    )
    cbar = fig.colorbar(sc, ax=ax)
    # cbar.set_label(r"weight $m_j$ dom")
    cbar.set_label(r"overlap $m_l$ , $m_s$")

    if annotate:
        for _, row in df_labeled.iterrows():
            label = f"$\\mu$={int(row['mu'])}" if not np.isnan(row["mu"]) else "$\\mu$=?"
            label = f"{label}, $m_s$ dom = {row['ms_dom']}"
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
        f"E={E_field} V/cm, B={B_field} G"
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()

# =====================================================================
# 9) SELECTION D'UN SOUS-ENSEMBLE D'ETATS (mu, m_l, m_s)
# =====================================================================

def select_states(
    df_labeled: pd.DataFrame,
    selection_mu_ml_ms,
) -> pd.DataFrame:
    """Ne conserve, dans df_labeled, que les états dont le triplet
    (mu, m_l dominant, m_s dominant) figure dans selection_mu_ml_ms.

    selection_mu_ml_ms : liste de tuples (mu, m_l, m_s)
    """
    mask = np.zeros(len(df_labeled), dtype=bool)
    for mu_target, ml_target, ms_target in selection_mu_ml_ms:
        mask |= (
            (df_labeled["mu"] == mu_target)
            & np.isclose(df_labeled["ml_dom"], ml_target)
            & np.isclose(df_labeled["ms_dom"], ms_target)
        )
    sub = df_labeled[mask].copy()

    found = set(zip(sub["mu"], sub["ml_dom"], sub["ms_dom"]))
    for mu_t, ml_t, ms_t in selection_mu_ml_ms:
        if not any(
            mu_t == m and np.isclose(ml_t, l) and np.isclose(ms_t, s)
            for (m, l, s) in found
        ):
            print(f"[avertissement] triplet (mu={mu_t}, m_l={ml_t}, m_s={ms_t}) introuvable dans df_labeled.")

    return sub.sort_values("energy").reset_index(drop=True)

# =====================================================================
# 10) TOMOGRAPHIE — matrice état x ket, |c|^2 au-dessus d'un seuil
# =====================================================================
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

def build_tomography_matrix_ls(
    data: EigenstateData,
    basis: "pi.BasisAtom",
    df_selection: pd.DataFrame,
    threshold: float = 1e-3,
) -> pd.DataFrame:
    """Comme build_tomography_matrix, mais reprojette chaque état propre sur
    la base découplée |n, l, s=1/2, m_l, m_s> via les coefficients de
    Clebsch-Gordan signés (somme cohérente des amplitudes sur j=l±1/2 qui
    partagent le même m_j = m_l + m_s -> important si le champ E mélange
    les deux j).
    """
    state_indices = df_selection["state_index"].astype(int).to_numpy()
    n_states = len(state_indices)

    # accumulation d'amplitudes (réelles) par ket découplé (n, l, m_l, m_s)
    amp_dict: dict[tuple[float, float, float, float], np.ndarray] = defaultdict(
        lambda: np.zeros(n_states)
    )

    for col, j_idx in enumerate(state_indices):
        c = np.asarray(data.coeffs[:, j_idx].todense()).ravel()
        idx_nonzero = np.nonzero(np.abs(c) > 1e-12)[0]
        for i in idx_nonzero:
            n_i, l_i, j_i, mj_i = data.n_arr[i], data.l_arr[i], data.j_arr[i], data.m_arr[i]
            amp_i = c[i]
            for ms_val in (0.5, -0.5):
                cg = cg_l_half(l_i, j_i, mj_i, ms_val)
                if cg == 0.0:
                    continue
                ml_val = mj_i - ms_val
                amp_dict[(n_i, l_i, ml_val, ms_val)][col] += amp_i * cg

    keys = list(amp_dict.keys())
    prob_matrix = np.array([np.abs(amp_dict[k]) ** 2 for k in keys])  # (n_kets_ls, n_etats)

    keep = np.nonzero(prob_matrix.max(axis=1) > threshold)[0]
    if len(keep) == 0:
        raise ValueError(f"Aucun ket |n,l,1/2,m_l,m_s> ne dépasse threshold={threshold}.")

    keys_keep = [keys[i] for i in keep]
    order = sorted(range(len(keys_keep)), key=lambda k: keys_keep[k])
    keys_keep = [keys_keep[i] for i in order]
    prob_keep = prob_matrix[keep][order]

    row_labels = [f"|{n:g},{l:g},1/2,{ml:g},{ms:g}>" for (n, l, ml, ms) in keys_keep]
    col_labels = [
        f"n={int(row.n_dom)},$\\mu$={row.mu:g},"
        f"$m_l$={row.ml_dom:g},$m_s$={row.ms_dom:g}"
        for _, row in df_selection.iterrows()
    ]

    return pd.DataFrame(prob_keep, index=row_labels, columns=col_labels)

def build_tomography_matrix(
    data: EigenstateData,
    basis: "pi.BasisAtom",
    df_selection: pd.DataFrame,
    threshold: float = 1e-3,
) -> pd.DataFrame:
    """Construit une matrice |c|^2, colonnes = états sélectionnés
    (labellisés n,mu,m_l,m_s), lignes = kets canoniques |n,l,j,m_j>
    retenus par au moins un état de la sélection (poids > threshold).

    Renvoie un DataFrame indexé par les labels de ket, trié par
    (n, l, j, m_j) ; colonnes triées dans l'ordre de df_selection.
    """
    kets = basis.kets
    n_kets = len(kets)

    # --- matrice brute |c|^2 : (n_kets, n_etats_selectionnes) ---
    state_indices = df_selection["state_index"].astype(int).to_numpy()
    prob_matrix = np.zeros((n_kets, len(state_indices)))
    for col, j_idx in enumerate(state_indices):
        c = np.asarray(data.coeffs[:, j_idx].todense()).ravel()
        prob_matrix[:, col] = np.abs(c) ** 2

    # --- lignes retenues : au moins un état dépasse le seuil sur ce ket ---
    keep_rows = np.nonzero(prob_matrix.max(axis=1) > threshold)[0]
    if len(keep_rows) == 0:
        raise ValueError(f"Aucun ket ne dépasse threshold={threshold} pour cette sélection.")

    # tri des lignes par (n, l, j, m_j)
    row_keys = [(kets[i].n, kets[i].l, kets[i].j, kets[i].m) for i in keep_rows]
    order = sorted(range(len(keep_rows)), key=lambda k: row_keys[k])
    keep_rows = keep_rows[order]

    row_labels = [f"|{kets[i].n:g},{kets[i].l:g},{kets[i].j:g},{kets[i].m:g}>" for i in keep_rows]
    col_labels = [
        f"n={int(row.n_dom)},$\\mu$={row.mu:g},"
        f"$m_l$={row.ml_dom:g},$m_s$={row.ms_dom:g}"
        for _, row in df_selection.iterrows()
    ]

    matrix = prob_matrix[np.ix_(keep_rows, np.arange(len(state_indices)))]
    return pd.DataFrame(matrix, index=row_labels, columns=col_labels)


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
    # --- diagonalisation (une seule fois pour toute la fenêtre [N_MIN, N_MAX]) ---
    system, basis = build_diagonalized_system(
        SPECIES, N_MIN, N_MAX, L_MAX,
        e_field_vec=E_field, b_field_vec=B_field, diamagnetism=DIAMAGNETISM,
    )
    print("\nPrepare eigenstates ...")
    data = prepare_eigenstate_data(system, basis, ENERGY_UNIT)

    print("\nClassify ...")
    # --- Étape A : n dominant pour TOUS les états propres ---
    df_n = classify_n_dominant(data)
    print("\nValeurs de m_j trouvées :", sorted(df_n["mj_dom"].unique()))
    print("Valeurs de n dominant trouvées :", sorted(df_n["n_dom"].unique()))

    # --- Étape B : (m_l, m_s) dominants + label mu, UNIQUEMENT pour N0 ---
    df_labeled = classify_ml_ms_and_mu(data, df_n, N0)
    print(f"\n{len(df_labeled)} état(s) avec n dominant = {N0}, labellisés en mu")
    print(df_labeled[["state_index", "energy", "mj_dom", "ml_dom", "ms_dom", "mu", "overlap_ml_ms"]])

    selection_mu_ml_ms = [(0, N0 - 1, 0.5), (0, N0 - 1, -0.5), \
                          (1, N0 - 2, 0.5), (1, N0 - 2, -0.5), (-1, N0 - 2, 0.5), (-1, N0 - 2, -0.5),\
                            (2, N0 - 3, 0.5), (2, N0 - 3, -0.5), (0, N0 - 3, 0.5), (0, N0 - 3, -0.5),(-2, N0 - 3, 0.5), (-2, N0 - 3, -0.5)]
    df_labeled_selection = select_states(df_labeled, selection_mu_ml_ms)
    print(f"\n{len(df_labeled_selection)} état(s) sélectionné(s) pour la tomographie")

    plot_energy_map(df_labeled_selection, N0, ENERGY_UNIT, annotate=True)

    THRESHOLD_TOMOGRAPHY = 1e-3
    # tomo_matrix = build_tomography_matrix(data, basis, df_labeled_selection, threshold=THRESHOLD_TOMOGRAPHY)
    # plot_tomography_matrix(tomo_matrix)

    tomo_matrix_ls = build_tomography_matrix_ls(data, basis, df_labeled_selection, threshold=THRESHOLD_TOMOGRAPHY)
    plot_tomography_matrix(tomo_matrix_ls)
