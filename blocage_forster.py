"""Blocage imparfait près d'une résonance de Förster : corrigé.

Unités : hbar = 1 ; C, delta, Omega sont des pulsations.
Base : |g> = |54m,5S>, |r> = |54m,45S>, |p> = |paire'>.
Impulsion carrée de durée T = pi/Omega, laser résonant avec 5S -> 45S nu.
"""
import numpy as np
import matplotlib.pyplot as plt


def hamiltonien(C, delta, Omega=1.0):
    return np.array([[0, Omega / 2, 0],
                     [Omega / 2, 0, C],
                     [0, C, delta]], dtype=float)


def populations_exactes(C, delta, Omega=1.0):
    """(P_r, P_p, P_hors_g) par diagonalisation numérique."""
    E, V = np.linalg.eigh(hamiltonien(C, delta, Omega))
    T = np.pi / Omega
    psi = V @ (np.exp(-1j * E * T) * V[0])      # V est réelle
    P = np.abs(psi) ** 2
    return P[1], P[2], P[1] + P[2]


def etats_habilles(C, delta):
    """Énergies E_+, E_- et poids w_+, w_- sur |r> (C non nul)."""
    racine = np.sqrt(delta**2 / 4 + C**2)
    E = np.array([delta / 2 + racine, delta / 2 - racine])
    w = C**2 / (C**2 + E**2)
    return E, w


def populations_ordre1(C, delta, Omega=1.0):
    """P_hors_g au premier ordre, sans light shifts."""
    E, w = etats_habilles(C, delta)
    T = np.pi / Omega
    return np.sum(Omega**2 * w / E**2 * np.sin(E * T / 2) ** 2)


def populations_analytiques(C, delta, Omega=1.0):
    """(P_r, P_p, P_hors_g) avec light shifts."""
    E, w = etats_habilles(C, delta)
    T = np.pi / Omega
    eps = Omega**2 * delta / (4 * C**2)
    Et = E + Omega**2 * w / (4 * E)
    F = (np.exp(-1j * eps * T) - np.exp(-1j * Et * T)) / (eps - Et)
    c_r = Omega / 2 * np.sum(w * F)
    c_p = Omega / (2 * C) * np.sum(w * E * F)
    P_r, P_p = abs(c_r) ** 2, abs(c_p) ** 2
    return P_r, P_p, P_r + P_p


if __name__ == "__main__":
    print("exact      ", populations_exactes(3, 3))
    print("analytique ", populations_analytiques(3, 3))
    print("ordre 1    ", populations_ordre1(3, 3))

    x = np.linspace(1, 5, 1000)                # x = C/Omega, delta = C / 2
    plt.semilogy(x, [populations_exactes(c, c*3/4)[2] for c in x], label="diago exacte")
    plt.semilogy(x, [populations_analytiques(c, c*3/4)[2] for c in x], "--",
                 label="analytique")
    plt.semilogy(x, [populations_ordre1(c, c*3/4) for c in x], ":",
                 label="ordre 1")
    plt.xlabel(r"$C/\Omega$  ($\delta=\frac{3}{4}C$)")
    plt.ylabel(r"$P_{\rm hors\ g}(\pi/\Omega)$")
    plt.ylim(1e-5, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig("populations.png", dpi=150)
    plt.show()
