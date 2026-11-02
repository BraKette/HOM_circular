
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


# ---------- 3) Hamiltonien de paire (GHz, base produit |a>|b>, indice a*k+b) ----------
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


# ---------- 4) évolution temporelle ----------
def evolve(H, psi0, times_ns):
    """psi(t) = exp(-i 2π H t) psi0 ; H en GHz, t en ns."""
    w, V = np.linalg.eigh(H)
    c0 = V.conj().T @ psi0
    phases = np.exp(-2j * np.pi * np.outer(times_ns, w))
    return (phases * c0) @ V.T


# ---------- 5) diagnostic des résonances depuis |a,a> ----------
def resonance_table(df_sel, H, ia, labels, top=10):
    E = df_sel["energy"].to_numpy()
    k = len(E)
    rows = []
    for b in range(k):
        for c in range(b, k):
            if (b, c) == (ia, ia):
                continue
            rows.append(dict(
                b=labels[b], c=labels[c],
                detuning_MHz=1e3 * (E[b] + E[c] - 2 * E[ia]),
                coupling_MHz=1e3 * abs(H[b * k + c, ia * k + ia]),
            ))
    df = pd.DataFrame(rows)
    return df.sort_values("detuning_MHz", key=abs).head(top)
