"""
=============================================================================
SIMULASI PERPINDAHAN PANAS DAN MASSA PADA SERBUK BOR BERBASIS MINYAK
Aplikasi Persamaan Diferensial Parsial - Thermal Desorption
=============================================================================

Model PDP:
    Persamaan panas konduksi pada partikel sferis (koordinat bola, simetri radial):

        ρ·c_p · ∂T/∂t = (k/r²) · ∂/∂r(r² · ∂T/∂r) + Q_source(r, T)

    Dengan:
        - T(r, t)  : distribusi suhu [K]
        - r        : koordinat radial [m]
        - t        : waktu [s]
        - ρ        : densitas partikel [kg/m³]
        - c_p      : kapasitas panas spesifik [J/kg·K]
        - k        : konduktivitas termal [W/m·K]
        - Q_source : suku sumber panas (endotermik penguapan) [W/m³]

Syarat Awal  : T(r, 0) = T0  (suhu awal merata)
Syarat Batas :
    - ∂T/∂r|_{r=0} = 0  (simetri di pusat partikel)
    - k · ∂T/∂r|_{r=R} = h · (T_wall - T(R,t))  (konveksi di permukaan)

Metode Numerik: Finite Difference Method (Crank-Nicolson scheme)
=============================================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from scipy.linalg import solve_banded
import warnings
warnings.filterwarnings('ignore')

# Folder output relatif terhadap lokasi skrip ini
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# PARAMETER FISIK (Nilai referensi: Wang & Liu, 2023)
# ─────────────────────────────────────────────────────────────────────────────

class DrillCuttingParams:
    """Parameter fisik serbuk bor berbasis minyak"""
    def __init__(self,
                 R=0.005,          # Radius partikel [m] (5 mm)
                 rho=1800,         # Densitas bulk [kg/m³]
                 cp=1200,          # Kapasitas panas spesifik [J/kg·K]
                 k=0.35,           # Konduktivitas termal [W/m·K]
                 h=85,             # Koefisien konveksi permukaan [W/m²·K]
                 T0=298.15,        # Suhu awal [K] (25°C)
                 T_wall=773.15,    # Suhu dinding reaktor [K] (500°C)
                 T_evap_water=373.15,  # Titik evaporasi air [K]
                 T_evap_oil=523.15,   # Titik evaporasi minyak ringan [K]
                 T_evap_hoil=623.15,  # Titik evaporasi minyak berat [K]
                 L_water=2.26e6,  # Panas laten penguapan air [J/kg]
                 L_oil=3.50e5,    # Panas laten penguapan minyak ringan [J/kg]
                 L_hoil=4.80e5,   # Panas laten penguapan minyak berat [J/kg]
                 x_water=0.12,    # Fraksi massa air awal [-]
                 x_oil=0.08,      # Fraksi massa minyak ringan awal [-]
                 x_hoil=0.05,     # Fraksi massa minyak berat awal [-]
                 dT_evap=20.0):   # Lebar zona transisi evaporasi [K]
        self.R = R
        self.rho = rho
        self.cp = cp
        self.k = k
        self.h = h
        self.T0 = T0
        self.T_wall = T_wall
        self.T_evap_water = T_evap_water
        self.T_evap_oil = T_evap_oil
        self.T_evap_hoil = T_evap_hoil
        self.L_water = L_water
        self.L_oil = L_oil
        self.L_hoil = L_hoil
        self.x_water = x_water
        self.x_oil = x_oil
        self.x_hoil = x_hoil
        self.dT_evap = dT_evap
        self.alpha = k / (rho * cp)  # Difusivitas termal [m²/s]


# ─────────────────────────────────────────────────────────────────────────────
# MODEL Q_SOURCE: Suku sumber panas endotermik (gaussian smoothed)
# ─────────────────────────────────────────────────────────────────────────────

def Q_source(T_arr, params, x_water_arr, x_oil_arr, x_hoil_arr):
    """
    Menghitung laju penyerapan panas endotermik penguapan [W/m³]
    menggunakan fungsi Gaussian untuk memuluskan transisi fasa.
    """
    def gaussian_rate(T, T_ev, dT):
        return np.exp(-0.5 * ((T - T_ev) / dT) ** 2) / (dT * np.sqrt(2 * np.pi))

    Q = np.zeros_like(T_arr)

    # Evaporasi air
    rate_w = gaussian_rate(T_arr, params.T_evap_water, params.dT_evap)
    Q -= params.rho * params.L_water * x_water_arr * rate_w

    # Evaporasi minyak ringan
    rate_o = gaussian_rate(T_arr, params.T_evap_oil, params.dT_evap)
    Q -= params.rho * params.L_oil * x_oil_arr * rate_o

    # Evaporasi minyak berat
    rate_ho = gaussian_rate(T_arr, params.T_evap_hoil, params.dT_evap)
    Q -= params.rho * params.L_hoil * x_hoil_arr * rate_ho

    return Q


def update_fractions(x, T_arr, T_evap, dT_evap, dt):
    """Update fraksi massa komponen berdasarkan penguapan"""
    rate = np.exp(-0.5 * ((T_arr - T_evap) / dT_evap) ** 2) / (dT_evap * np.sqrt(2 * np.pi))
    x_new = np.maximum(x - rate * x * dt, 0.0)
    return x_new


# ─────────────────────────────────────────────────────────────────────────────
# SOLVER PDP: Finite Difference (Crank-Nicolson, koordinat sferis)
# ─────────────────────────────────────────────────────────────────────────────

def solve_heat_equation(params, Nr=60, t_total=1800, dt=1.0):
    """
    Menyelesaikan persamaan panas pada partikel sferis:
        ρ·cp · ∂T/∂t = (k/r²) · ∂/∂r(r² · ∂T/∂r) + Q

    Returns:m6
        r    : array radius [m]
        t    : array waktu [s]
        T    : matriks suhu T[i_r, i_t] [K]
        xw   : profil fraksi air sepanjang waktu [Nr, Nt]
        xo   : profil fraksi minyak ringan
        xho  : profil fraksi minyak berat
    """
    r = np.linspace(0, params.R, Nr)
    dr = r[1] - r[0]
    Nt = int(t_total / dt) + 1
    t = np.linspace(0, t_total, Nt)

    alpha = params.alpha
    h, k_th, T_wall = params.h, params.k, params.T_wall

    # Inisialisasi
    T = np.full(Nr, params.T0)
    xw  = np.full(Nr, params.x_water)
    xo  = np.full(Nr, params.x_oil)
    xho = np.full(Nr, params.x_hoil)

    # Simpan snapshot setiap n_save langkah
    n_save = max(1, Nt // 300)
    T_hist  = [T.copy()]
    xw_hist = [xw.copy()]
    xo_hist = [xo.copy()]
    xho_hist= [xho.copy()]
    t_hist  = [0.0]

    # Koefisien Crank-Nicolson
    lam = alpha * dt / (2 * dr**2)

    for n in range(Nt - 1):
        Q = Q_source(T, params, xw, xo, xho)
        Q_rhs = Q / (params.rho * params.cp)

        # Bangun matriks tridiagonal (banded format)
        ab = np.zeros((3, Nr))
        rhs = np.zeros(Nr)

        for i in range(1, Nr - 1):
            ri = r[i]
            # Koefisien berbasis koordinat sferis
            # ∂/∂r(r²·∂T/∂r) ≈ (1/dr²)[r_{i+½}²(T_{i+1}-T_i) - r_{i-½}²(T_i-T_{i-1})] / ri²
            rph = (ri + 0.5 * dr) ** 2
            rmh = (ri - 0.5 * dr) ** 2
            c_plus  = alpha * dt * rph / (ri**2 * dr**2)
            c_minus = alpha * dt * rmh / (ri**2 * dr**2)

            # LHS (implisit, faktor 0.5)
            ab[0, i+1] = -0.5 * c_plus          # superdiagonal
            ab[1, i]   =  1 + 0.5 * (c_plus + c_minus)  # diagonal
            ab[2, i-1] = -0.5 * c_minus         # subdiagonal

            # RHS (eksplisit, faktor 0.5)
            rhs[i] = (T[i]
                      + 0.5 * c_plus  * (T[i+1] - T[i])
                      - 0.5 * c_minus * (T[i]   - T[i-1])
                      + dt * Q_rhs[i])

        # BC di r=0: simetri → T[0] = T[1]  (∂T/∂r = 0)
        ab[1, 0] = 1.0
        ab[0, 1] = -1.0
        rhs[0]   = 0.0

        # BC di r=R: konveksi → k·(T[N-1]-T[N-2])/dr = h·(T_wall - T[N-1])
        # Rearranging: T[N-1]·(k/dr + h) - T[N-2]·(k/dr) = h·T_wall
        ab[1, Nr-1] =  (k_th / dr + h)
        ab[2, Nr-2] = -(k_th / dr)
        rhs[Nr-1]   = h * T_wall

        # Solve banded system
        T_new = solve_banded((1, 1), ab, rhs)
        T_new = np.maximum(T_new, params.T0)  # suhu tidak boleh < T0
        T = T_new

        # Update fraksi massa
        xw  = update_fractions(xw,  T, params.T_evap_water, params.dT_evap, dt)
        xo  = update_fractions(xo,  T, params.T_evap_oil,   params.dT_evap, dt)
        xho = update_fractions(xho, T, params.T_evap_hoil,  params.dT_evap, dt)

        if (n + 1) % n_save == 0:
            T_hist.append(T.copy())
            xw_hist.append(xw.copy())
            xo_hist.append(xo.copy())
            xho_hist.append(xho.copy())
            t_hist.append(t[n+1])

    return (r,
            np.array(t_hist),
            np.array(T_hist).T,
            np.array(xw_hist).T,
            np.array(xo_hist).T,
            np.array(xho_hist).T)


# ─────────────────────────────────────────────────────────────────────────────
# ANALISIS KESETIMBANGAN TERMAL
# ─────────────────────────────────────────────────────────────────────────────

def find_equilibrium(r, t, T, params, tol=0.5):
    """
    Mencari titik kesetimbangan termal:
    Kondisi: max(dT_center/dt) < tol K/s (suhu pusat sudah stabil)
    """
    T_center = T[0, :]  # suhu di r=0
    dT_dt = np.abs(np.gradient(T_center, t))

    # Cari waktu pertama kali perubahan suhu < tol SETELAH suhu naik signifikan
    # (lewati fase awal flat di mana dT/dt juga ~0)
    T_threshold = params.T0 + 0.05 * (params.T_wall - params.T0)
    i_start = np.where(T_center > T_threshold)[0]
    i_start = i_start[0] if len(i_start) else len(t) // 4

    idx_eq = np.where((dT_dt < tol) & (np.arange(len(t)) > i_start))[0]
    if len(idx_eq) > 0:
        i_eq = idx_eq[0]
        t_eq = t[i_eq]
        T_eq = T_center[i_eq]
    else:
        i_eq = len(t) - 1
        t_eq = t[-1]
        T_eq = T_center[-1]

    return t_eq, T_eq, i_eq


# ─────────────────────────────────────────────────────────────────────────────
# ANALISIS SENSITIVITAS PARAMETER
# ─────────────────────────────────────────────────────────────────────────────

def sensitivity_analysis(base_params, Nr=50, t_total=1800, dt=2.0):
    """
    Analisis sensitivitas: variasikan satu parameter, lihat dampak pada
    - Waktu kesetimbangan
    - Suhu pusat akhir
    """
    results = {}

    # 1. Variasi radius partikel
    R_vals = [0.002, 0.003, 0.005, 0.007, 0.010]
    t_eq_R, T_eq_R = [], []
    for R in R_vals:
        p = DrillCuttingParams(R=R)
        r, t, T, *_ = solve_heat_equation(p, Nr=Nr, t_total=t_total, dt=dt)
        t_eq, T_eq, _ = find_equilibrium(r, t, T, p)
        t_eq_R.append(t_eq)
        T_eq_R.append(T_eq - 273.15)
    results['R'] = {'vals': [v*1000 for v in R_vals], 'label': 'Radius Partikel R [mm]',
                    't_eq': t_eq_R, 'T_eq': T_eq_R}

    # 2. Variasi suhu dinding reaktor
    Tw_vals = [573.15, 623.15, 673.15, 723.15, 773.15]
    t_eq_Tw, T_eq_Tw = [], []
    for Tw in Tw_vals:
        p = DrillCuttingParams(T_wall=Tw)
        r, t, T, *_ = solve_heat_equation(p, Nr=Nr, t_total=t_total, dt=dt)
        t_eq, T_eq, _ = find_equilibrium(r, t, T, p)
        t_eq_Tw.append(t_eq)
        T_eq_Tw.append(T_eq - 273.15)
    results['T_wall'] = {'vals': [v-273.15 for v in Tw_vals], 'label': 'Suhu Dinding T_wall [°C]',
                          't_eq': t_eq_Tw, 'T_eq': T_eq_Tw}

    # 3. Variasi konduktivitas termal
    k_vals = [0.15, 0.25, 0.35, 0.50, 0.70]
    t_eq_k, T_eq_k = [], []
    for k in k_vals:
        p = DrillCuttingParams(k=k)
        r, t, T, *_ = solve_heat_equation(p, Nr=Nr, t_total=t_total, dt=dt)
        t_eq, T_eq, _ = find_equilibrium(r, t, T, p)
        t_eq_k.append(t_eq)
        T_eq_k.append(T_eq - 273.15)
    results['k'] = {'vals': k_vals, 'label': 'Konduktivitas Termal k [W/m·K]',
                    't_eq': t_eq_k, 'T_eq': T_eq_k}

    # 4. Variasi kadar air awal
    xw_vals = [0.05, 0.08, 0.12, 0.16, 0.20]
    t_eq_xw, T_eq_xw = [], []
    for xw in xw_vals:
        p = DrillCuttingParams(x_water=xw)
        r, t, T, *_ = solve_heat_equation(p, Nr=Nr, t_total=t_total, dt=dt)
        t_eq, T_eq, _ = find_equilibrium(r, t, T, p)
        t_eq_xw.append(t_eq)
        T_eq_xw.append(T_eq - 273.15)
    results['x_water'] = {'vals': [v*100 for v in xw_vals], 'label': 'Kadar Air Awal [%]',
                           't_eq': t_eq_xw, 'T_eq': T_eq_xw}

    return results


# ─────────────────────────────────────────────────────────────────────────────
# VISUALISASI
# ─────────────────────────────────────────────────────────────────────────────

def create_main_figure(r, t, T, xw, xo, xho, params):
    """Grafik utama: distribusi suhu + profil fraksi massa"""

    T_C = T - 273.15
    T_wall_C = params.T_wall - 273.15

    # Temukan kesetimbangan
    t_eq, T_eq, i_eq = find_equilibrium(r, t, T, params)
    T_eq_C = T_eq - 273.15

    # Colormap khusus
    colors_heat = ['#0d1b2a', '#1b4f72', '#2e86c1', '#f39c12', '#e74c3c', '#922b21']
    cmap_heat = LinearSegmentedColormap.from_list('heat_crit', colors_heat, N=256)

    fig = plt.figure(figsize=(18, 14), facecolor='#0a0a0f')
    fig.patch.set_facecolor('#0a0a0f')

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.38,
                           left=0.07, right=0.97, top=0.91, bottom=0.07)

    ax_title_color = '#e8d5b7'
    ax_bg = '#0f0f1a'
    grid_color = '#1e1e2e'
    tick_color = '#8888aa'

    def style_ax(ax, title, xlabel, ylabel):
        ax.set_facecolor(ax_bg)
        ax.set_title(title, color=ax_title_color, fontsize=11, fontweight='bold', pad=8)
        ax.set_xlabel(xlabel, color=tick_color, fontsize=9)
        ax.set_ylabel(ylabel, color=tick_color, fontsize=9)
        ax.tick_params(colors=tick_color, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor('#2a2a3e')
        ax.grid(True, color=grid_color, lw=0.5, alpha=0.7)

    # ── 1. Distribusi Suhu Spasial pada berbagai waktu ──────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    style_ax(ax1, '① Distribusi Suhu Radial T(r,t)', 'Radius r [mm]', 'Suhu T [°C]')

    t_snapshots = np.linspace(0, len(t)-1, 10, dtype=int)
    cmap_snap = plt.cm.plasma
    for idx, i_t in enumerate(t_snapshots):
        color = cmap_snap(idx / len(t_snapshots))
        lw = 2.5 if idx in [0, len(t_snapshots)-1] else 1.2
        label = f't = {t[i_t]:.0f} s'
        ax1.plot(r*1000, T_C[:, i_t], color=color, lw=lw, label=label)

    # Tandai suhu evaporasi
    for T_ev, label_ev, col_ev in [
        (params.T_evap_water-273.15, 'T_evap air', '#3498db'),
        (params.T_evap_oil-273.15,   'T_evap minyak ringan', '#f39c12'),
        (params.T_evap_hoil-273.15,  'T_evap minyak berat', '#e74c3c'),
    ]:
        ax1.axhline(T_ev, color=col_ev, lw=0.8, ls='--', alpha=0.6, label=label_ev)

    ax1.set_xlim(0, params.R*1000)
    ax1.legend(fontsize=7, loc='lower right', facecolor='#0f0f1a',
               labelcolor=ax_title_color, framealpha=0.8, ncol=2)

    # ── 2. Evolusi Suhu Pusat (r=0) terhadap Waktu ─────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    style_ax(ax2, '② Evolusi Suhu Pusat Partikel', 'Waktu t [s]', 'T_center [°C]')

    ax2.plot(t, T_C[0, :], color='#f1c40f', lw=2.0, label='T(r=0, t)')
    ax2.axvline(t_eq, color='#2ecc71', lw=1.5, ls='--', label=f'Kesetimbangan\nt={t_eq:.0f}s')
    ax2.axhline(T_eq_C, color='#e74c3c', lw=1.0, ls=':', alpha=0.7,
                label=f'T_eq={T_eq_C:.1f}°C')
    ax2.scatter([t_eq], [T_eq_C], color='#2ecc71', s=60, zorder=5)
    ax2.legend(fontsize=7, facecolor='#0f0f1a', labelcolor=ax_title_color, framealpha=0.8)

    # ── 3. Peta Kontur Suhu (r vs t) ────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, :2])
    style_ax(ax3, '③ Peta Warna Distribusi Suhu T(r,t)', 'Waktu t [s]', 'Radius r [mm]')

    TT, RR = np.meshgrid(t, r*1000)
    cf = ax3.contourf(TT, RR, T_C, levels=60, cmap=cmap_heat)
    cb = fig.colorbar(cf, ax=ax3, pad=0.01)
    cb.set_label('T [°C]', color=tick_color, fontsize=9)
    cb.ax.yaxis.set_tick_params(color=tick_color, labelcolor=tick_color, labelsize=8)
    ax3.axvline(t_eq, color='#2ecc71', lw=1.5, ls='--', alpha=0.9, label=f'Kesetimbangan t={t_eq:.0f}s')
    ax3.legend(fontsize=8, facecolor='#0f0f1a', labelcolor=ax_title_color)

    # ── 4. Profil Fraksi Massa di Pusat Partikel ─────────────────────────────
    ax4 = fig.add_subplot(gs[1, 2])
    style_ax(ax4, '④ Evolusi Fraksi Massa (r=0)', 'Waktu t [s]', 'Fraksi Massa [-]')

    ax4.plot(t, xw[0, :],  color='#3498db', lw=1.8, label='Air (x_w)')
    ax4.plot(t, xo[0, :],  color='#f39c12', lw=1.8, label='Minyak ringan (x_o)')
    ax4.plot(t, xho[0, :], color='#e74c3c', lw=1.8, label='Minyak berat (x_ho)')
    ax4.axvline(t_eq, color='#2ecc71', lw=1.0, ls='--', alpha=0.7)
    ax4.set_ylim(-0.005, max(params.x_water, params.x_oil, params.x_hoil)*1.1)
    ax4.legend(fontsize=7.5, facecolor='#0f0f1a', labelcolor=ax_title_color, framealpha=0.8)

    # ── 5. Laju Perubahan Suhu dT/dt di pusat ───────────────────────────────
    ax5 = fig.add_subplot(gs[2, 0])
    style_ax(ax5, '⑤ Laju Perubahan Suhu Pusat dT/dt', 'Waktu t [s]', 'dT/dt [°C/s]')

    dT_dt_center = np.gradient(T_C[0, :], t)
    ax5.plot(t, dT_dt_center, color='#9b59b6', lw=1.5)
    ax5.axhline(0, color='#555', lw=0.8, ls='--')
    ax5.axvline(t_eq, color='#2ecc71', lw=1.0, ls='--', alpha=0.7, label=f't_eq={t_eq:.0f}s')

    # Tandai zona evaporasi (perlambatan)
    for T_ev, label_ev, col_ev in [
        (params.T_evap_water-273.15, 'Ev. air', '#3498db'),
        (params.T_evap_oil-273.15,   'Ev. minyak ringan', '#f39c12'),
    ]:
        idx_zone = np.where(np.abs(T_C[0, :] - T_ev) < 15)[0]
        if len(idx_zone):
            ax5.axvspan(t[idx_zone[0]], t[idx_zone[-1]], alpha=0.12, color=col_ev, label=label_ev)
    ax5.legend(fontsize=7, facecolor='#0f0f1a', labelcolor=ax_title_color)
    ax5.fill_between(t, dT_dt_center, 0, where=dT_dt_center > 0,
                     alpha=0.15, color='#e74c3c')

    # ── 6. Profil Gradien Suhu Spasial pada t_eq ────────────────────────────
    ax6 = fig.add_subplot(gs[2, 1])
    style_ax(ax6, '⑥ Gradien Suhu ∂T/∂r pada Kesetimbangan', 'Radius r [mm]', '∂T/∂r [°C/mm]')

    dT_dr_eq = np.gradient(T_C[:, i_eq], r*1000)
    ax6.plot(r*1000, dT_dr_eq, color='#1abc9c', lw=2.0)
    ax6.fill_between(r*1000, dT_dr_eq, alpha=0.15, color='#1abc9c')
    ax6.axhline(0, color='#555', lw=0.8, ls='--')
    ax6.set_xlim(0, params.R*1000)

    # ── 7. Distribusi Akhir Semua Fraksi Massa (spasial) ────────────────────
    ax7 = fig.add_subplot(gs[2, 2])
    style_ax(ax7, '⑦ Distribusi Fraksi Massa Akhir (Spasial)', 'Radius r [mm]', 'Fraksi Massa [-]')

    ax7.plot(r*1000, xw[:, -1],  color='#3498db', lw=2.0, label='Air (akhir)')
    ax7.plot(r*1000, xo[:, -1],  color='#f39c12', lw=2.0, label='Minyak ringan (akhir)')
    ax7.plot(r*1000, xho[:, -1], color='#e74c3c', lw=2.0, label='Minyak berat (akhir)')
    ax7.set_xlim(0, params.R*1000)
    ax7.legend(fontsize=7.5, facecolor='#0f0f1a', labelcolor=ax_title_color)

    # ── JUDUL UTAMA ───────────────────────────────────────────────────────────
    fig.text(0.5, 0.965,
             'SIMULASI PERPINDAHAN PANAS & MASSA PADA SERBUK BOR BERBASIS MINYAK',
             ha='center', va='top', fontsize=14, fontweight='bold',
             color='#e8d5b7', fontfamily='monospace')
    fig.text(0.5, 0.945,
             'Thermal Desorption — PDP Konduksi Panas Sferis | Finite Difference (Crank-Nicolson)',
             ha='center', va='top', fontsize=9, color='#7777aa')

    plt.savefig(os.path.join(OUTPUT_DIR, '01_distribusi_suhu_utama.png'),
                dpi=150, bbox_inches='tight', facecolor='#0a0a0f')
    print("✓ Saved: 01_distribusi_suhu_utama.png")
    return fig


def create_sensitivity_figure(sens_results):
    """Grafik analisis sensitivitas parameter"""

    fig, axes = plt.subplots(2, 4, figsize=(20, 9), facecolor='#0a0a0f')
    fig.patch.set_facecolor('#0a0a0f')

    ax_bg      = '#0f0f1a'
    grid_color = '#1e1e2e'
    tick_color = '#8888aa'
    title_color= '#e8d5b7'

    param_colors = ['#e74c3c', '#f39c12', '#2ecc71', '#3498db']
    param_keys = list(sens_results.keys())
    param_labels = [sens_results[k]['label'] for k in param_keys]

    for col, (key, color) in enumerate(zip(param_keys, param_colors)):
        d = sens_results[key]
        vals   = d['vals']
        t_eq   = d['t_eq']
        T_eq   = d['T_eq']

        for row, (ax, y_data, ylabel, row_title) in enumerate(zip(
            [axes[0, col], axes[1, col]],
            [t_eq, T_eq],
            ['Waktu Kesetimbangan [s]', 'Suhu Akhir Pusat [°C]'],
            [f'Waktu Kesetimbangan\nvs {d["label"]}',
             f'Suhu Akhir Pusat\nvs {d["label"]}']
        )):
            ax.set_facecolor(ax_bg)
            ax.set_title(row_title, color=title_color, fontsize=8.5, fontweight='bold', pad=6)
            ax.set_xlabel(d['label'], color=tick_color, fontsize=8)
            ax.set_ylabel(ylabel, color=tick_color, fontsize=8)
            ax.tick_params(colors=tick_color, labelsize=7.5)
            for sp in ax.spines.values():
                sp.set_edgecolor('#2a2a3e')
            ax.grid(True, color=grid_color, lw=0.5, alpha=0.7)

            ax.plot(vals, y_data, color=color, lw=2.0, marker='o',
                    markersize=7, markerfacecolor='white', markeredgecolor=color, markeredgewidth=1.5)
            ax.fill_between(vals, y_data, alpha=0.10, color=color)

            # Anotasi nilai
            for x_, y_ in zip(vals, y_data):
                ax.annotate(f'{y_:.0f}', (x_, y_),
                            textcoords='offset points', xytext=(0, 8),
                            ha='center', fontsize=7, color=color)

    fig.text(0.5, 0.98,
             'ANALISIS SENSITIVITAS PARAMETER — THERMAL DESORPTION SERBUK BOR',
             ha='center', va='top', fontsize=13, fontweight='bold',
             color='#e8d5b7', fontfamily='monospace')
    fig.text(0.5, 0.965,
             'Dampak variasi parameter fisik terhadap waktu kesetimbangan dan suhu akhir',
             ha='center', va='top', fontsize=9, color='#7777aa')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(OUTPUT_DIR, '02_analisis_sensitivitas.png'),
                dpi=150, bbox_inches='tight', facecolor='#0a0a0f')
    print("✓ Saved: 02_analisis_sensitivitas.png")
    return fig


def print_summary(r, t, T, xw, xo, xho, params):
    """Cetak ringkasan numerik hasil simulasi"""
    t_eq, T_eq, i_eq = find_equilibrium(r, t, T, params)

    print("\n" + "="*65)
    print("  RINGKASAN SIMULASI PERPINDAHAN PANAS SERBUK BOR")
    print("="*65)
    print(f"  Parameter Partikel:")
    print(f"    Radius          : {params.R*1000:.1f} mm")
    print(f"    Densitas        : {params.rho} kg/m³")
    print(f"    Konduktivitas   : {params.k} W/m·K")
    print(f"    Difusivitas     : {params.alpha*1e6:.3f} ×10⁻⁶ m²/s")
    print(f"    Suhu Awal       : {params.T0-273.15:.1f} °C")
    print(f"    Suhu Dinding    : {params.T_wall-273.15:.1f} °C")
    print(f"\n  Fraksi Massa Awal:")
    print(f"    Air             : {params.x_water*100:.1f} %")
    print(f"    Minyak ringan   : {params.x_oil*100:.1f} %")
    print(f"    Minyak berat    : {params.x_hoil*100:.1f} %")
    print(f"\n  Hasil Simulasi:")
    print(f"    Waktu Kesetimbangan  : {t_eq:.1f} s  ({t_eq/60:.2f} menit)")
    print(f"    Suhu Pusat (eq.)     : {T_eq-273.15:.2f} °C")
    print(f"    Suhu Permukaan (eq.) : {T[r.argmax(), i_eq]-273.15:.2f} °C")
    print(f"    ΔT radial (eq.)      : {(T[-1, i_eq]-T[0, i_eq]):.2f} K")
    print(f"\n  Fraksi Massa Sisa (r=0, t_final):")
    print(f"    Air             : {xw[0,-1]*100:.3f} %")
    print(f"    Minyak ringan   : {xo[0,-1]*100:.3f} %")
    print(f"    Minyak berat    : {xho[0,-1]*100:.3f} %")
    print("="*65)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("="*65)
    print("  APLIKASI PDP: THERMAL DESORPTION SERBUK BOR BERBASIS MINYAK")
    print("  Departemen Matematika - Universitas Airlangga 2026")
    print("="*65)

    # ── Inisialisasi parameter ───────────────────────────────────────────────
    params = DrillCuttingParams(
        R=0.005,       # 5 mm
        rho=1800,
        cp=1200,
        k=0.35,
        h=85,
        T0=298.15,     # 25°C
        T_wall=773.15, # 500°C
        x_water=0.12,
        x_oil=0.08,
        x_hoil=0.05,
    )

    # ── Solve PDP ────────────────────────────────────────────────────────────
    print("\n[1/3] Menyelesaikan PDP konduksi panas sferis (Crank-Nicolson)...")
    r, t, T, xw, xo, xho = solve_heat_equation(
        params, Nr=60, t_total=1800, dt=0.5
    )
    print(f"      Grid: Nr=60, Nt={len(t)} snapshot, t_max={t[-1]:.0f}s")

    # ── Print Ringkasan ───────────────────────────────────────────────────────
    print_summary(r, t, T, xw, xo, xho, params)

    # ── Plot Utama ───────────────────────────────────────────────────────────
    print("\n[2/3] Membuat grafik distribusi suhu & fraksi massa...")
    fig1 = create_main_figure(r, t, T, xw, xo, xho, params)

    # ── Analisis Sensitivitas ─────────────────────────────────────────────────
    print("\n[3/3] Menjalankan analisis sensitivitas parameter...")
    print("      (Ini memerlukan beberapa saat...)")
    sens = sensitivity_analysis(params, Nr=40, t_total=1800, dt=2.0)
    fig2 = create_sensitivity_figure(sens)

    print("\n✓ Semua selesai! Output tersimpan di folder outputs/")
    print("  - 01_distribusi_suhu_utama.png")
    print("  - 02_analisis_sensitivitas.png")

    plt.show()
