#!/usr/bin/env python3
"""
WS2 BIC (Bound State in the Continuum) Energy-Momentum Dispersion Simulation
=============================================================================

Reproduces the energy-momentum dispersion from:
  "Polariton condensate far-detuned from exciton resonance in WS2
   bound states in the continuum"
  Nature Communications (2025), DOI: 10.1038/s41467-025-67454-5

Structure: 50 nm thick WS2 photonic crystal slab with square nanohole array
  - Period:         a = 480 nm
  - Hole diameter:  d = 140 nm
  - WS2 thickness:  t = 50 nm
  - Substrate:      SiO2

Methods:
  1. Coupled oscillator model (3x3 Hamiltonian) for polariton dispersion
  2. Temporal coupled-mode theory (TCMT) for angle-resolved reflectance
     with BIC linewidth physics: gamma_rad(k) ~ k^2 -> 0 at Gamma point
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpec
import matplotlib.ticker as mticker

# ============================================================
# Physical constants & structure parameters
# ============================================================
hc = 1239.84193   # eV·nm

# Structure (from the paper)
a = 480.0          # period [nm]
d_hole = 140.0     # nanohole diameter [nm]
t_WS2 = 50.0       # WS2 thickness [nm]

# A exciton energy
E_A = 2.00         # [eV]


# ============================================================
# Photonic guided mode dispersion (zone-folded at Gamma)
# ============================================================
def photonic_bands(kx_um, E0, vg, half_gap):
    """
    Zone-folded guided mode dispersion around the Gamma point.

    The photonic crystal grating folds the guided slab modes by
    reciprocal lattice vectors G = 2pi/a. Counter-propagating modes
    hybridise at Gamma, opening a photonic band gap 2*half_gap.

    E_lower(k) = E0 - sqrt(Delta^2 + (vg*k)^2)   [BIC at Gamma]
    E_upper(k) = E0 + sqrt(Delta^2 + (vg*k)^2)

    Parameters
    ----------
    kx_um : array, in-plane wavevector [1/um]
    E0 : mid-gap energy [eV]
    vg : group velocity [eV*um]
    half_gap : half the photonic gap [eV]
    """
    return (E0 - np.sqrt(half_gap**2 + (vg * kx_um)**2),
            E0 + np.sqrt(half_gap**2 + (vg * kx_um)**2))


# ============================================================
# Coupled oscillator model (3x3)
# ============================================================
def solve_polariton(kx_um, p):
    """
    Diagonalise the 3x3 coupled oscillator Hamiltonian:

        H(k) = | E_ph1(k)   0        V1 |
               |   0       E_ph2(k)   V2 |
               |  V1        V2       E_X |

    where E_ph1, E_ph2 are the zone-folded photonic bands
    and E_X is the A-exciton energy.

    Returns
    -------
    evals : (N, 3) eigenvalues (LP, MP, UP) sorted ascending
    xfrac : (N, 3) exciton Hopfield coefficient |X|^2
    """
    E1, E2 = photonic_bands(kx_um, p['E0'], p['vg'], p['half_gap'])
    n = len(kx_um)
    evals = np.zeros((n, 3))
    xfrac = np.zeros((n, 3))
    for i in range(n):
        H = np.array([[E1[i], 0,       p['V1']],
                       [0,     E2[i],   p['V2']],
                       [p['V1'], p['V2'], p['E_X']]])
        w, v = np.linalg.eigh(H)
        idx = np.argsort(w)
        evals[i] = w[idx]
        xfrac[i] = np.abs(v[2, idx])**2
    return evals, xfrac


# ============================================================
# TCMT: synthetic angle-resolved reflectance
# ============================================================
def tcmt_reflectance_map(energies, kx_um, mode_func, gamma0,
                          gamma_nr=0.002, bg=0.50, asymmetry=0.0):
    """
    Generate a synthetic angle-resolved reflectance map using
    temporal coupled-mode theory.

    Key physics: symmetry-protected BIC -> radiation linewidth
    vanishes quadratically at Gamma:
        gamma_rad(k) = gamma0 * k^2

    Each resonance produces a Fano-shaped feature in reflectance.
    The depth of the feature scales with gamma_rad / (gamma_rad + gamma_nr),
    so it vanishes at Gamma (BIC = perfectly dark mode).

    Parameters
    ----------
    energies : 1-D energy array [eV]
    kx_um    : 1-D k array [1/um]
    mode_func : callable(kx) -> list of mode energies
    gamma0   : radiative linewidth scale [eV]
    gamma_nr : non-radiative loss [eV]
    bg       : background reflectance
    asymmetry : Fano asymmetry parameter q (0 = Lorentzian)
    """
    nE, nK = len(energies), len(kx_um)
    R = np.full((nE, nK), bg)

    for j, kx in enumerate(kx_um):
        modes = mode_func(kx)
        gamma_r = gamma0 * kx**2          # BIC: gamma_rad ~ k^2
        gamma_t = gamma_r + gamma_nr
        contrast = gamma_r / (gamma_r + gamma_nr)

        for Em in modes:
            x = (energies - Em) / gamma_t  # normalised detuning
            if abs(asymmetry) > 1e-6:
                # Fano lineshape
                fano = (x + asymmetry)**2 / (x**2 + 1)
                R[:, j] -= contrast * (1 - fano) * bg * 0.85
            else:
                # Lorentzian
                lor = 1.0 / (x**2 + 1)
                R[:, j] -= contrast * lor * bg * 0.85

    return np.clip(R, 0, 1)


# ============================================================
# Parameters matched to the paper
# ============================================================
# Photonic band parameters:
#   BIC at Gamma: E_ph1(0) = E0 - half_gap = 1.43 eV
#   Upper band:   E_ph2(0) = E0 + half_gap = 1.73 eV
ph_params = dict(E0=1.58, vg=0.065, half_gap=0.150)

# Polariton parameters:
#   Rabi splitting = 2V = 294 meV
pol_params = dict(
    E0=1.58, vg=0.065, half_gap=0.150,
    E_X=2.00,       # A exciton
    V1=0.147,       # coupling (lower band <-> exciton)
    V2=0.147,       # coupling (upper band <-> exciton)
)


# ============================================================
# Utilities
# ============================================================
def kx_um_to_angle(kx, E_ref=1.55):
    """Convert k [1/um] to angle [deg] at a reference energy."""
    sin_th = kx * hc * 1e-3 / (2 * np.pi * E_ref)
    return np.degrees(np.arcsin(np.clip(sin_th, -1, 1)))


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 65)
    print("WS2 BIC Energy-Momentum Dispersion Simulation")
    print("Nat. Commun. (2025) DOI: 10.1038/s41467-025-67454-5")
    print("=" * 65)

    # k-vector grid
    kx = np.linspace(0, 5.0, 800)
    ang = kx_um_to_angle(kx)

    # ----------------------------------------------------------
    # 1. Coupled oscillator model
    # ----------------------------------------------------------
    print("\n[1/4] Coupled oscillator polariton dispersion...")
    evals, xfrac = solve_polariton(kx, pol_params)
    LP, MP, UP = evals[:, 0], evals[:, 1], evals[:, 2]
    E1, E2 = photonic_bands(kx, **ph_params)

    # ----------------------------------------------------------
    # 2. TCMT: bare photonic reflectance
    # ----------------------------------------------------------
    print("[2/4] TCMT bare photonic reflectance...")
    nE_b = 600
    energies_bare = np.linspace(1.15, 1.95, nE_b)
    kx_map = np.linspace(0, 4.5, 400)

    def bare_modes(k):
        e1, e2 = photonic_bands(np.array([k]), **ph_params)
        return [e1[0], e2[0]]

    R_bare = tcmt_reflectance_map(
        energies_bare, kx_map, bare_modes,
        gamma0=0.022, gamma_nr=0.0015, bg=0.50, asymmetry=0.3)

    # ----------------------------------------------------------
    # 3. TCMT: polariton reflectance (full range)
    # ----------------------------------------------------------
    print("[3/4] TCMT polariton reflectance...")
    nE_p = 700
    energies_pol = np.linspace(1.15, 2.30, nE_p)

    def pol_modes(k):
        ev, _ = solve_polariton(np.array([k]), pol_params)
        return list(ev[0])

    R_pol = tcmt_reflectance_map(
        energies_pol, kx_map, pol_modes,
        gamma0=0.018, gamma_nr=0.0025, bg=0.50, asymmetry=0.25)

    # ----------------------------------------------------------
    # 4. Plot
    # ----------------------------------------------------------
    print("[4/4] Generating publication-quality figure...")

    ang_map = kx_um_to_angle(kx_map)
    ang_model = kx_um_to_angle(kx)

    fig = plt.figure(figsize=(16, 14))
    gs = GridSpec(2, 2, figure=fig, hspace=0.28, wspace=0.30)

    # ========== (a) Bare photonic reflectance ==========
    ax = fig.add_subplot(gs[0, 0])
    KM, EM = np.meshgrid(ang_map, energies_bare)
    im = ax.pcolormesh(KM, EM, R_bare, cmap='inferno', shading='auto',
                       vmin=0.05, vmax=0.55, rasterized=True)
    # Overlay bare photonic bands
    ax.plot(ang_model, E1, 'w--', lw=1.0, alpha=0.5, label='Photonic bands')
    ax.plot(ang_model, E2, 'w--', lw=1.0, alpha=0.5)

    # BIC annotation
    ax.annotate('', xy=(0.3, 1.43), xytext=(0.3, 1.25),
                arrowprops=dict(arrowstyle='->', color='white', lw=2))
    ax.text(1.5, 1.24, 'BIC', fontsize=14, fontweight='bold', color='white',
            bbox=dict(boxstyle='round,pad=0.3', fc='black', alpha=0.8))

    # Q-factor divergence sketch: vertical dashed at Gamma
    ax.axvline(0, color='white', ls=':', lw=0.5, alpha=0.3)

    cb = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label('Reflectance', fontsize=11)
    ax.set_xlabel('Angle [deg]', fontsize=12)
    ax.set_ylabel('Energy [eV]', fontsize=12)
    ax.set_title('(a) Bare photonic dispersion (TCMT)',
                 fontsize=13, fontweight='bold')
    ax.set_xlim(0, max(ang_map))
    ax.set_ylim(1.15, 1.95)

    # ========== (b) Polariton reflectance ==========
    ax = fig.add_subplot(gs[0, 1])
    KM2, EM2 = np.meshgrid(ang_map, energies_pol)
    im2 = ax.pcolormesh(KM2, EM2, R_pol, cmap='inferno', shading='auto',
                        vmin=0.05, vmax=0.55, rasterized=True)
    # Overlay polariton branches
    ax.plot(ang_model, LP, 'c-', lw=1.2, alpha=0.6)
    ax.plot(ang_model, MP, 'c-', lw=1.2, alpha=0.6)
    ax.plot(ang_model, UP, 'c-', lw=1.2, alpha=0.6)
    ax.axhline(E_A, color='lime', ls=':', lw=1, alpha=0.5)

    # Labels
    ax.text(max(ang_map)*0.85, LP[-1]+0.01, 'LP', fontsize=11,
            color='cyan', fontweight='bold')
    ax.text(max(ang_map)*0.85, MP[-1]+0.01, 'MP', fontsize=11,
            color='cyan', fontweight='bold')
    ax.text(max(ang_map)*0.85, UP[-1]-0.04, 'UP', fontsize=11,
            color='cyan', fontweight='bold')
    ax.text(max(ang_map)*0.7, E_A+0.02, 'A exciton', fontsize=9,
            color='lime', alpha=0.7)

    ax.annotate('pol-BIC', xy=(0.5, LP[0]), fontsize=12, fontweight='bold',
                color='white',
                bbox=dict(boxstyle='round,pad=0.3', fc='black', alpha=0.8),
                xytext=(8, 1.25),
                arrowprops=dict(arrowstyle='->', color='white', lw=2))

    cb2 = plt.colorbar(im2, ax=ax, shrink=0.85, pad=0.02)
    cb2.set_label('Reflectance', fontsize=11)
    ax.set_xlabel('Angle [deg]', fontsize=12)
    ax.set_ylabel('Energy [eV]', fontsize=12)
    ax.set_title('(b) Polariton dispersion (TCMT)',
                 fontsize=13, fontweight='bold')
    ax.set_xlim(0, max(ang_map))
    ax.set_ylim(1.15, 2.30)

    # ========== (c) Coupled oscillator model ==========
    ax = fig.add_subplot(gs[1, 0])

    # Bare modes (dashed)
    ax.plot(ang_model, E1, color='gray', ls='--', lw=1.2, alpha=0.5,
            label=r'Bare photonic $E_{ph1}, E_{ph2}$')
    ax.plot(ang_model, E2, color='gray', ls='--', lw=1.2, alpha=0.5)
    ax.axhline(E_A, color='green', ls='--', lw=1.2, alpha=0.5,
               label=f'A exciton ({E_A} eV)')

    # Polariton branches coloured by exciton fraction
    for b in range(3):
        pts = np.column_stack([ang_model, evals[:, b]]).reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap='coolwarm', norm=plt.Normalize(0, 1))
        lc.set_array(xfrac[:, b])
        lc.set_linewidth(3.0)
        ax.add_collection(lc)

    ax.set_xlim(0, 45)
    ax.set_ylim(1.15, 2.30)
    ax.set_xlabel('Angle [deg]', fontsize=12)
    ax.set_ylabel('Energy [eV]', fontsize=12)
    ax.set_title('(c) Coupled oscillator model',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=9, loc='upper left',
              framealpha=0.8, edgecolor='gray')

    sm = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(0, 1))
    sm.set_array([])
    cb3 = plt.colorbar(sm, ax=ax, shrink=0.85, pad=0.02)
    cb3.set_label(r'Exciton fraction $|X|^2$', fontsize=11)

    # Branch labels
    ax.text(40, LP[-1]-0.015, 'LP', fontsize=11, color='navy',
            fontweight='bold', ha='center')
    ax.text(40, MP[-1]+0.015, 'MP', fontsize=11, color='purple',
            fontweight='bold', ha='center')
    ax.text(40, UP[-1]+0.015, 'UP', fontsize=11, color='darkred',
            fontweight='bold', ha='center')

    # BIC marker
    ax.plot(0, LP[0], 'o', ms=10, mfc='yellow', mec='black', mew=1.5,
            zorder=10)
    ax.annotate('pol-BIC\n(dark state)', xy=(0, LP[0]),
                fontsize=10, fontweight='bold', color='black',
                bbox=dict(boxstyle='round,pad=0.3', fc='yellow', alpha=0.9),
                xytext=(8, 1.22),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

    # Detuning annotation
    ax.annotate('', xy=(44, E1[0]), xytext=(44, E_A),
                arrowprops=dict(arrowstyle='<->', color='red', lw=1.5))
    ax.text(44.5, (E1[0]+E_A)/2, r'$\Delta$=570 meV',
            fontsize=9, color='red', rotation=90, va='center')

    # ========== (d) Hopfield coefficients ==========
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(ang_model, xfrac[:, 0]*100, 'b-', lw=2.5, label='LP (lower polariton)')
    ax.plot(ang_model, xfrac[:, 1]*100, 'g-', lw=2.5, label='MP (middle polariton)')
    ax.plot(ang_model, xfrac[:, 2]*100, 'r-', lw=2.5, label='UP (upper polariton)')
    ax.axhline(6, color='gray', ls=':', lw=1.5, alpha=0.8)
    ax.fill_between(ang_model, 0, xfrac[:, 0]*100, alpha=0.12, color='blue')
    ax.set_xlim(0, 45)
    ax.set_ylim(0, 100)
    ax.set_xlabel('Angle [deg]', fontsize=12)
    ax.set_ylabel('Exciton fraction [%]', fontsize=12)
    ax.set_title('(d) Hopfield coefficients $|X|^2$',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, loc='right', framealpha=0.9, edgecolor='gray')

    # Annotate the 6% line
    ax.annotate(r'$|X_{LP}|^2 \approx 6\%$ (photon-like)',
                xy=(15, 6), fontsize=10, color='blue', fontweight='bold',
                bbox=dict(fc='white', alpha=0.8, ec='blue', lw=0.8),
                xytext=(15, 20),
                arrowprops=dict(arrowstyle='->', color='blue', lw=1.2))

    ax.yaxis.set_major_locator(mticker.MultipleLocator(20))
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(5))
    ax.grid(True, alpha=0.2)

    # ========== Suptitle ==========
    fig.suptitle(
        r'WS$_2$ BIC Polariton Energy-Momentum Dispersion'
        '\n'
        r'$a$ = 480 nm  |  $d$ = 140 nm  |  $t$ = 50 nm  |  '
        r'$\hbar\Omega_R$ = 294 meV  |  '
        r'BIC @ $\Gamma$: 1.43 eV  |  '
        r'$E_X^A$ = 2.00 eV',
        fontsize=13, fontweight='bold', y=0.995
    )

    plt.savefig('/home/user/HelloWorld/ws2_bic_dispersion.png', dpi=200,
                bbox_inches='tight', facecolor='white')
    print("\nFigure saved: ws2_bic_dispersion.png")

    # ----------------------------------------------------------
    # Print summary table
    # ----------------------------------------------------------
    E1g = ph_params['E0'] - ph_params['half_gap']
    E2g = ph_params['E0'] + ph_params['half_gap']
    print("\n" + "=" * 65)
    print("PARAMETER SUMMARY")
    print("=" * 65)
    print(f"  {'Structure':<35s}")
    print(f"    Period a                    = {a:.0f} nm")
    print(f"    Hole diameter d             = {d_hole:.0f} nm")
    print(f"    WS2 thickness t             = {t_WS2:.0f} nm")
    print(f"    Fill fraction               = {1 - np.pi*(d_hole/2)**2/a**2:.3f}")
    print()
    print(f"  {'Photonic bands at Gamma':<35s}")
    print(f"    Lower band (BIC)            = {E1g:.3f} eV")
    print(f"    Upper band                  = {E2g:.3f} eV")
    print(f"    Photonic band gap           = {2*ph_params['half_gap']*1e3:.0f} meV")
    print(f"    Group velocity vg           = {ph_params['vg']*1e3:.1f} meV·um")
    print()
    print(f"  {'Exciton-polariton coupling':<35s}")
    print(f"    A exciton energy            = {pol_params['E_X']:.3f} eV")
    print(f"    Coupling strength V         = {pol_params['V1']*1e3:.0f} meV")
    print(f"    Rabi splitting 2V           = {2*pol_params['V1']*1e3:.0f} meV")
    print(f"    Detuning (E_ph1 - E_X)      = {(E1g-pol_params['E_X'])*1e3:.0f} meV")
    print()
    print(f"  {'Polariton branches at Gamma':<35s}")
    print(f"    LP  = {LP[0]:.3f} eV   (|X|^2 = {xfrac[0,0]*100:.1f}%)")
    print(f"    MP  = {MP[0]:.3f} eV   (|X|^2 = {xfrac[0,1]*100:.1f}%)")
    print(f"    UP  = {UP[0]:.3f} eV   (|X|^2 = {xfrac[0,2]*100:.1f}%)")
    print("=" * 65)


if __name__ == '__main__':
    main()
