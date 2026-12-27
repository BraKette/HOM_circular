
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
def pair_hamiltonian(df_sel, dips, R_um, theta_deg, E_ref, phi_deg=0.0):
    dx, dy, dz = dips
    th, ph = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    n = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    dn = n[0] * dx + n[1] * dy + n[2] * dz

    E = df_sel["energy"].to_numpy() - E_ref
    k = len(E)
    I = np.eye(k)

    V = np.kron(dx, dx) + np.kron(dy, dy) + np.kron(dz, dz) - 3 * np.kron(dn, dn)
    pref = HARTREE_GHZ * (A0_UM / R_um) ** 3
    H0 = np.kron(np.diag(E), I) + np.kron(I, np.diag(E))
    return H0 + pref * V, pref * V

def construct_effective_spin_H(df_sel, i_11, i_02, i_20, H_pair, unit_to_kHz):
    k = len(df_sel)
    # vecteurs de base : |aa>, |S> = (|bc>+|cb>)/sqrt2, |A> = (|bc>-|cb>)/sqrt2
    def basis_vec(*idx_coef):
        v = np.zeros(k * k, dtype=complex)
        for i, c in idx_coef:
            v[i] = c
        return v

    v_aa = basis_vec((i_11, 1.0))
    v_S  = basis_vec((i_02, 1/np.sqrt(2)), (i_20,  1/np.sqrt(2)))
    v_A  = basis_vec((i_02, 1/np.sqrt(2)), (i_20, -1/np.sqrt(2)))

    # projection : H_sub = P^† H P
    P = np.column_stack([v_aa, v_S])
    H_sub = (P.conj().T @ H_pair @ P) * unit_to_kHz

    # on retire l'énergie moyenne -> forme (1/2)[[-delta, Omega],[Omega*, delta]]
    E_mean = np.trace(H_sub).real / 2
    H_eff = H_sub - E_mean * np.eye(2)

    delta = (H_sub[1, 1] - H_sub[0, 0]).real              # E_S - E_aa (inclut V_bc + <2,0|V_dd | 0,2> - V_aa)
    Omega = 2 * H_sub[0, 1]                               # = 2 sqrt2 W
    E_A   = (v_A.conj() @ H_pair @ v_A).real * unit_to_kHz     # état noir, pour info
    coupling_A = (v_aa.conj() @ H_pair @ v_A) * unit_to_kHz    # doit être ~0

    np.set_printoptions(precision=3, suppress=True)
    print("Attention, pas vérifié :")
    print("H_eff (kHz), base {|aa>, |S>} :")
    print(H_eff)
    print(f"delta = {delta:.3f} kHz | |Omega| = {abs(Omega):.3f} kHz | "
        f"Omega_eff = sqrt(delta^2+|Omega|^2) = {np.hypot(delta, abs(Omega)):.3f} kHz")
    print(f"<1,1|H|A> = {abs(coupling_A):.2e} kHz (état noir, doit être ≈ 0) ; "
        f"E_A - E_S = {E_A - H_sub[1,1].real:.3f} kHz ")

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

    detuning_MHz = 1e3 * np.real(H[prod_state2, prod_state2] - H[prod_state1, prod_state1])

    mat_elem_MHz = 1e3 * abs(H[prod_state2, prod_state1]) # < prod_state1 | H | prod_state2 >
    
    coupling_MHz = np.sqrt(2)*mat_elem_MHz # < prod_state1 | H | prod_state2 + inverse_prod_state2 > / sqrt(2)

    freq_exchange = np.sqrt(detuning_MHz**2  + 4*coupling_MHz**2)

    return detuning_MHz, mat_elem_MHz, coupling_MHz, freq_exchange