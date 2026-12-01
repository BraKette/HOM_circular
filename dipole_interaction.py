
import numpy as np
import pandas as pd
from scipy.constants import physical_constants as pc


HARTREE_GHZ = pc["hartree-hertz relationship"][0] / 1e9
A0_UM = pc["Bohr radius"][0] * 1e6

# ---------- 2) dipôles dans la base des états sélectionnés ----------
def selected_dipoles(data, basis, df_sel):
    cols = df_sel["state_index"].astype(int).to_numpy()
    C = data.coeffs[:, cols]                       # (n_kets, k), sparse
    dq = {}
    for q in (-1, 0, 1):
        D = basis.get_matrix_elements(basis, "electric_dipole", q, unit="e * a0")
        dq[q] = (C.conj().T @ D @ C).toarray()
    dx = (dq[-1] - dq[+1]) / np.sqrt(2)
    dy = 1j * (dq[-1] + dq[+1]) / np.sqrt(2)
    dz = dq[0]
    return dx, dy, dz


# ---------- 3) Hamiltonien de paire (GHz, dans la base produit |a>|b>, indice a*k+b) ----------
def pair_hamiltonian(df_sel, dips, R_um, theta_deg, phi_deg=0.0):
    dx, dy, dz = dips
    th, ph = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    n = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    dn = n[0] * dx + n[1] * dy + n[2] * dz

    E = df_sel["energy"].to_numpy() - df_sel["energy"].mean()
    k = len(E)
    I = np.eye(k)

    V = np.kron(dx, dx) + np.kron(dy, dy) + np.kron(dz, dz) - 3 * np.kron(dn, dn)
    pref = HARTREE_GHZ * (A0_UM / R_um) ** 3
    H0 = np.kron(np.diag(E), I) + np.kron(I, np.diag(E))
    return H0 + pref * V


def pair_interaction_energy(dips, state_a, state_b, R_um, theta_deg, phi_deg=0.0):
    """Décalage diagonal de |state_a>|state_b> dû à V_dd, en GHz."""
    dx, dy, dz = dips
    k = dx.shape[0]
    if any(d.shape != (k, k) for d in dips):
        raise ValueError("Les matrices dipolaires doivent être carrées et de même taille.")
    if not 0 <= state_a < k or not 0 <= state_b < k:
        raise IndexError(f"Les indices d'état doivent être compris entre 0 et {k - 1}.")
    if not np.isfinite(R_um) or R_um <= 0:
        raise ValueError("La distance R_um doit être un nombre fini strictement positif.")

    th, ph = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    n = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    dn = n[0] * dx + n[1] * dy + n[2] * dz
    expectation = (
        dx[state_a, state_a] * dx[state_b, state_b]
        + dy[state_a, state_a] * dy[state_b, state_b]
        + dz[state_a, state_a] * dz[state_b, state_b]
        - 3 * dn[state_a, state_a] * dn[state_b, state_b]
    )
    pref = HARTREE_GHZ * (A0_UM / R_um) ** 3
    return float(np.real_if_close(pref * expectation))


# ---------- 4) évolution temporelle ----------
def evolve(H, psi0, times_us):
    """psi(t) = exp(-i 2π H t) psi0 ; H en GHz, t en us."""
    w, V = np.linalg.eigh(H)
    c0 = V.conj().T @ psi0
    phases = np.exp(-2j * np.pi * np.outer(times_us*1e3, w))
    return (phases * c0) @ V.T


# ---------- 5) diagnostic des résonances depuis |a,a> ----------
def resonance_table(df_sel, H, i_a, labels, top=10):
    E = df_sel["energy"].to_numpy()
    k = len(E)
    rows = []
    for b in range(k):
        for c in range(b, k): # ne parcourt que les paires (b, c > b)
            if (b, c) == (i_a, i_a):
                continue
            rows.append(dict(
                b=labels[b], c=labels[c],
                detuning_1atom_MHz=1e3 * (E[b] + E[c] - 2 * E[i_a]),
                coupling_2atoms_MHz=1e3 * abs(H[b * k + c, i_a * k + i_a]),
            ))
    df = pd.DataFrame(rows)
    return df.sort_values("detuning_1atom_MHz", key=abs).head(top)

def detuning_and_mat_element(H, prod_state1, prod_state2):

    detuning_MHz = 1e3 * (abs(H[prod_state2, prod_state2]) - np.abs(H[prod_state1, prod_state1]))
    mat_elem_MHz = 1e3 * abs(H[prod_state2, prod_state1]) # < prod_state1 | H | prod_state2 >
    
    coupling_MHz = np.sqrt(2)*mat_elem_MHz # < prod_state1 | H | prod_state2 + inverse_prod_state2 > / sqrt(2)

    freq_exchange = np.sqrt(detuning_MHz**2  + 4*coupling_MHz**2)

    return detuning_MHz, mat_elem_MHz, coupling_MHz, freq_exchange