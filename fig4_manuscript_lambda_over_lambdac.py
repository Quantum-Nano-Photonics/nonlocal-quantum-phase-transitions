from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Tinos', 'Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'axes.linewidth': 0.8,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
})

def clean_xy(x, y):
    xy = [(xi, yi) for xi, yi in zip(x, y) if yi is not None]
    return np.array([p[0] for p in xy]), np.array([p[1] for p in xy])

def style_axis(ax):
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)
    ax.tick_params(labelsize=10, length=3, pad=2)
    ax.set_xlim(0, 3.02/xscale)
    ax.grid(False)

def common_crossing_x(
    x0, y0, x1, y1, x2, y2,
    search_window=None
):

    x0, y0 = clean_xy(x0, y0)
    x1, y1 = clean_xy(x1, y1)
    x2, y2 = clean_xy(x2, y2)

    x_min = max(x0.min(), x1.min(), x2.min())
    x_max = min(x0.max(), x1.max(), x2.max())

    if search_window is not None:
        lo, hi = search_window
        x_min = max(x_min, lo)
        x_max = min(x_max, hi)

    x_common = np.linspace(x_min, x_max, 3000)

    y0_interp = np.interp(x_common, x0, y0)
    y1_interp = np.interp(x_common, x1, y1)
    y2_interp = np.interp(x_common, x2, y2)

    spread = (
        np.abs(y0_interp - y1_interp)
        + np.abs(y1_interp - y2_interp)
        + np.abs(y0_interp - y2_interp)
    )

    return x_common[np.argmin(spread)]

class HandlerStackedLines(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                       width, height, fontsize, trans):
        artists = []
        n = len(orig_handle)

        if n == 1:
            ys = [ydescent + height / 2]
        else:
            ys = np.linspace(
                ydescent + 0.95 * height,
                ydescent + 0.05 * height,
                n
            )

        for line, y in zip(orig_handle, ys):
            artists.append(Line2D(
                [xdescent, xdescent + width],
                [y, y],
                color=line.get_color(),
                lw=line.get_linewidth(),
                ls=line.get_linestyle(),
                marker=line.get_marker(),
                markersize=line.get_markersize(),
                markerfacecolor=line.get_markerfacecolor(),
                markeredgecolor=line.get_markeredgecolor(),
                transform=trans
            ))
        return artists

purple = ['#003d1a', '#145f2a', '#3fc06d', '#7fd8a8']  #actually for green
reds   = ['#b10026', '#e31a1c', '#fc9272']
blues  = ['#08306b', '#2171b5', '#6baed6']

lw = 1.5
ms = 3.0
num_marker = 'o'
lambda_c = 2.01
xscale = lambda_c  # normalize x-axis so lambda_c appears at x = 1

# ============================================================
# HEATMAP DATA PREPARATION
# ============================================================

# ---------- HEATMAP AB ----------

lambda_full = np.array([
    0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7,
    0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.6,
    1.8, 2.0, 2.2, 2.3, 2.4, 2.5, 2.8, 3.0
])

Ba_r00 = np.array([
    4.44089210e-16, 3.20006580e-05, 1.41941214e-04, 3.55580909e-04,
    7.07173783e-04, 1.24220619e-03, 2.02186998e-03, 3.12908737e-03,
    4.67707019e-03, 6.82146681e-03, 9.77755018e-03, 1.38451639e-02,
    1.94400782e-02, 2.71387262e-02, 5.22868103e-02, 7.21762191e-02,
    1.34695036e-01, 2.36678656e-01, 3.70378301e-01, 4.37123836e-01,
    4.95502122e-01, 5.41745569e-01, 6.14166082e-01, 6.30791338e-01
])

Ba_r01 = np.array([
    6.30606678e-14, 7.93285845e-05, 2.40186045e-04, 5.09304659e-04,
    9.21830619e-04, 1.52444640e-03, 2.37967858e-03, 3.57195457e-03,
    5.21614515e-03, 7.46963158e-03, 1.05500056e-02, 1.47571930e-02,
    2.05068202e-02, 2.83729625e-02, 5.38568488e-02, 7.38716809e-02,
    1.36339153e-01, 2.37480500e-01, 3.69553743e-01, 4.35508203e-01,
    4.93350018e-01, 5.39420539e-01, 6.12700131e-01, 6.29760995e-01
])

Ba_r02 = np.array([
    1.50990331e-14, 2.17457911e-04, 5.26413485e-04, 9.56645856e-04,
    1.54614451e-03, 2.34496639e-03, 3.41945914e-03, 4.85832300e-03,
    6.78106767e-03, 9.34981644e-03, 1.27857127e-02, 1.73914610e-02,
    2.35815830e-02, 3.19212915e-02, 5.83385994e-02, 7.86887573e-02,
    1.40952664e-01, 2.39657287e-01, 3.67110924e-01, 4.30819187e-01,
    4.87120409e-01, 5.32650788e-01, 6.08231829e-01, 6.26550088e-01
])

Ba_r03 = np.array([
    3.50830476e-14, 4.35077442e-04, 9.77697776e-04, 1.66157026e-03,
    2.52921087e-03, 3.63572718e-03, 5.05329264e-03, 6.87671501e-03,
    9.23185228e-03, 1.22871613e-02, 1.62689266e-02, 2.14818495e-02,
    2.83359239e-02, 3.73798849e-02, 6.51378623e-02, 8.59303126e-02,
    1.47722192e-01, 2.42633228e-01, 3.63152090e-01, 4.23488287e-01,
    4.77425650e-01, 5.22006042e-01, 6.00613521e-01, 6.20831008e-01
])

Ba_r04 = np.array([
   -1.33226763e-15, 7.18273999e-04, 1.56494154e-03, 2.57844999e-03,
    3.80732999e-03, 5.31235885e-03, 7.17207334e-03, 9.48832794e-03,
    1.23941546e-02, 1.60642555e-02, 2.07288613e-02, 2.66916581e-02,
    3.43521331e-02, 4.42316007e-02, 7.34926263e-02, 9.47069903e-02,
    1.55613575e-01, 2.45736559e-01, 3.57863839e-01, 4.14114666e-01,
    4.65101193e-01, 5.08303634e-01, 5.89772955e-01, 6.12176731e-01
])

r_vals_ab = [0.0, 0.1, 0.2, 0.3, 0.4]
Ba_rows = [Ba_r00, Ba_r01, Ba_r02, Ba_r03, Ba_r04]

points_lambda_ab = []
points_r_ab = []
points_Ba = []

for r_val, row in zip(r_vals_ab, Ba_rows):
    points_lambda_ab.extend(lambda_full)
    points_r_ab.extend(np.full_like(lambda_full, r_val))
    points_Ba.extend(row)

points_lambda_ab = np.array(points_lambda_ab)
points_r_ab = np.array(points_r_ab)
points_Ba = np.array(points_Ba)

lambda_grid_ab = np.linspace(points_lambda_ab.min(), points_lambda_ab.max(), 400)
r_grid_ab = np.linspace(points_r_ab.min(), points_r_ab.max(), 250)

Lambda_ab, R_ab = np.meshgrid(lambda_grid_ab, r_grid_ab)

heatmap_ab = griddata(
    (points_lambda_ab, points_r_ab),
    points_Ba,
    (Lambda_ab, R_ab),
    method="cubic"
)

heatmap_ab_linear = griddata(
    (points_lambda_ab, points_r_ab),
    points_Ba,
    (Lambda_ab, R_ab),
    method="linear"
)

heatmap_ab = np.where(np.isnan(heatmap_ab), heatmap_ab_linear, heatmap_ab)
heatmap_ab = np.clip(heatmap_ab, 0, None)

# ---------- HEATMAP CD ----------

diff_BcBd_r00 = np.array([
    0., 0., 0., 0., 0., 0., 0., 0.,
    0., 0., 0., 0., 0., 0., 0., 0.,
    0., 0., 0., 0., 0., 0., 0., 0.
])

diff_BcBd_r01 = np.array([
   -9.21225984e-10, 3.46555084e-05, 1.22278271e-04, 2.75900011e-04,
    5.10195281e-04, 8.43849297e-04, 1.30203889e-03, 1.91606767e-03,
    2.72939694e-03, 3.79910267e-03, 5.20154813e-03, 7.03892280e-03,
    9.44397153e-03, 1.25883560e-02, 2.19102254e-02, 2.84273599e-02,
    4.42975439e-02, 5.51595625e-02, 4.39249108e-02, 3.13131974e-02,
    1.93522444e-02, 1.05728680e-02, -5.73064448e-04, -1.47318864e-03
])

diff_BcBd_r02 = np.array([
    3.95018351e-10, 1.22956965e-04, 3.43358844e-04, 6.89215944e-04,
    1.18879036e-03, 1.87848436e-03, 2.80651920e-03, 4.03608531e-03,
    5.65135696e-03, 7.76492001e-03, 1.05274537e-02, 1.41407887e-02,
    1.88693377e-02, 2.50508446e-02, 4.34014334e-02, 5.62585761e-02,
    8.76118896e-02, 1.08502372e-01, 8.48680888e-02, 6.07355105e-02,
    3.87147781e-02, 2.32761759e-02, 2.21979055e-03, -2.67080330e-03
])

diff_BcBd_r03 = np.array([
   -2.85028234e-09, 2.93632614e-04, 7.26622978e-04, 1.33893766e-03,
    2.16992366e-03, 3.27190940e-03, 4.71453580e-03, 6.58998650e-03,
    9.02076914e-03, 1.21726526e-02, 1.62646631e-02, 2.15935692e-02,
    2.85451559e-02, 3.76173479e-02, 6.45352602e-02, 8.34104722e-02,
    1.29381888e-01, 1.58510853e-01, 1.20415413e-01, 8.67008034e-02,
    5.74302513e-02, 3.75088417e-02, 8.42813997e-03, -2.56964619e-03
])

diff_BcBd_r04 = np.array([
    5.43401822e-08, 5.57342703e-04, 1.30202513e-03, 2.28316732e-03,
    3.54594756e-03, 5.15806804e-03, 7.20883107e-03, 9.81866274e-03,
    1.31466725e-02, 1.74068360e-02, 2.28829021e-02, 2.99555829e-02,
    3.91225127e-02, 5.10238227e-02, 8.61015245e-02, 1.10563533e-01,
    1.69500703e-01, 2.03966266e-01, 1.49102314e-01, 1.08136751e-01,
    7.43614906e-02, 5.11861524e-02, 1.53869912e-02, -7.81123213e-04
])

r_vals_cd = [0.0, 0.1, 0.2, 0.3, 0.4]
diff_rows = [
    diff_BcBd_r00,
    diff_BcBd_r01,
    diff_BcBd_r02,
    diff_BcBd_r03,
    diff_BcBd_r04
]

points_lambda_cd = []
points_r_cd = []
points_diff = []

for r_val, row in zip(r_vals_cd, diff_rows):
    points_lambda_cd.extend(lambda_full)
    points_r_cd.extend(np.full_like(lambda_full, r_val))
    points_diff.extend(row)

points_lambda_cd = np.array(points_lambda_cd)
points_r_cd = np.array(points_r_cd)
points_diff = np.array(points_diff)

lambda_grid_cd = np.linspace(points_lambda_cd.min(), points_lambda_cd.max(), 400)
r_grid_cd = np.linspace(points_r_cd.min(), points_r_cd.max(), 250)

Lambda_cd, R_cd = np.meshgrid(lambda_grid_cd, r_grid_cd)

heatmap_cd = griddata(
    (points_lambda_cd, points_r_cd),
    points_diff,
    (Lambda_cd, R_cd),
    method="cubic"
)

heatmap_cd_linear = griddata(
    (points_lambda_cd, points_r_cd),
    points_diff,
    (Lambda_cd, R_cd),
    method="linear"
)

heatmap_cd = np.where(np.isnan(heatmap_cd), heatmap_cd_linear, heatmap_cd)

# ============================================================
# FIGURE
# ============================================================

fig, axes = plt.subplots(2, 4, figsize=(9.2, 5.2), sharex=False)

plt.subplots_adjust(
    left=0.07,
    right=0.985,
    bottom=0.11,
    top=0.865,
    wspace=0.30,
    hspace=0.28)

# ============================================================
# (a) AB photon number
# ============================================================

ax = axes[0,0]

for y, color, marker, lbl, x in [
    (avg_na0, purple[1], 'o', r'Num. a,b, $\epsilon=0.0125$', lambda_values1_user),
    (avg_na1, purple[2], '^', r'Num. a,b, $\epsilon=0.025$', lambda_values),
    (avg_na2, purple[3], 's', r'Num. a,b, $\epsilon=0.05$', lambda_values),
]:
    xx, yy = clean_xy(x, y)
    ax.plot(xx/xscale, yy, marker=num_marker, ms=ms, lw=lw, color=color)

xx, yy = clean_xy(lambda_values0, avg_na0p01)
ax.plot(xx, yy, marker=num_marker, ms=ms, lw=lw, color=purple[0])

r = 0.5
Nr = np.sinh(r)**2
omega = 2.0
Gamma = 0.2

lam1 = np.linspace(0, 1.99, 400)
mean_photon = Nr + (Nr + 0.5) * (lam1**2) / ((omega**2 + Gamma**2) - lam1**2)
ax.plot(lam1/xscale, mean_photon, color=purple[0], lw=1.4, ls='-.')

for eps, col, xmax in [
    (0.01, purple[0], 3.0),
    (0.025, purple[1], 3.5),
    (0.05, purple[2], 3.0),
    (0.1, purple[3], 3.0)
]:
    lam2 = np.linspace(2.05, xmax, 500)
    Omega = 2*np.sqrt(lam2**2 - Gamma**2) - omega
    Omega_c2 = Omega**2 + Gamma**2
    n_fluct = (Nr + 0.5) * (Omega**2 + Gamma**2) / (
        Omega_c2 - (omega**2 + Gamma**2)
    ) - 0.5
    mod_g2 = (np.sqrt(lam2**2 - Gamma**2) - omega) / (2*eps)
    n_after = n_fluct + mod_g2

    if eps == 0.01:
        ax.plot(lam2/xscale, n_after, color=col, lw=1.2, ls='-.')

ax.axvline(1, color='0.45', lw=1.1, ls='--')

ax.set_ylabel(r"$\langle n_{a,b} \rangle$", labelpad=2, fontsize=12)
style_axis(ax)
ax.set_ylim(bottom=0, top=25)

ax.text(
    0.02, 0.96, '(a)',
    transform=ax.transAxes,
    va='top',
    fontsize=12,
    fontweight='bold'
)

# ============================================================
# (b) AB covariance
# ============================================================

ax = axes[0,1]

for y, color, marker, x in [
    (covariances0cd, purple[1], 'o', lambda_values1_user),
    (covariances1cd, purple[2], '^', lambda_values),
    (covariances2cd, purple[3], 's', lambda_values),
]:
    xx, yy = clean_xy(x, y)
    ax.plot(xx/xscale, yy, marker=num_marker, ms=ms, lw=lw, color=color)

ax.set_ylabel(r"$\langle P_a P_b \rangle$", labelpad=2, fontsize=12)
ax.set_ylim(bottom=0, top=0.5)

ax.axvline(1, color='0.45', lw=1.1, ls='--')

style_axis(ax)

ax.text(
    0.02, 0.96, '(b)',
    transform=ax.transAxes,
    va='top',
    fontsize=12,
    fontweight='bold'
)

# ============================================================
# (c) AB binder
# ============================================================

ax = axes[0,2]

for y, color, marker, x in [
    (binder_cumulant0ab, purple[1], 'o', lambda_values1_user),
    (binder_cumulant1ab, purple[2], '^', lambda_values),
    (binder_cumulant2ab, purple[3], 's', lambda_values),
]:
    xx, yy = clean_xy(x, y)
    ax.plot(xx/xscale, yy, marker=num_marker, ms=ms, lw=lw, color=color)

ax.axvline(1, color='0.45', lw=1.1, ls='--')

ax.set_ylabel(r"$\mathcal{B}^{max}_{a,b}$", labelpad=2, fontsize=12)

style_axis(ax)

ax.text(
    0.02, 0.96, '(c)',
    transform=ax.transAxes,
    va='top',
    fontsize=12,
    fontweight='bold'
)

# ============================================================
# (d) HEATMAP AB
# ============================================================

ax = axes[0,3]

im1 = ax.imshow(
    heatmap_ab,
    origin="lower",
    extent=[
        lambda_grid_ab.min()/xscale,
        lambda_grid_ab.max()/xscale,
        r_grid_ab.min(),
        r_grid_ab.max()
    ],
    aspect="auto",
    cmap="copper",
    interpolation="bicubic")
#YlOrBr

ax.set_ylabel(r"$r$")
ax.axvline(1, color='0.45', lw=1.1, ls='--')

ax.tick_params(direction="in", top=True, right=True)

ax.text(
    0.02, 0.96, '(d)',
    transform=ax.transAxes,
    va='top',
    fontsize=12,
    fontweight='bold'
)

cbar1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)
cbar1.ax.tick_params(labelsize=8)
cbar1.set_label(r"$B_a/B_b$", fontsize=10)

# ============================================================
# (e) CD photon number
# ============================================================

ax = axes[1,0]

for y, color, marker, x in [
    (avg_nc0, reds[0], 'o', lambda_values1_user),
    (avg_nc1, reds[1], '^', lambda_values),
    (avg_nc2, reds[2], 's', lambda_values),
    (avg_nd0, blues[0], 'o', lambda_values1_user),
    (avg_nd1, blues[1], '^', lambda_values),
    (avg_nd2, blues[2], 's', lambda_values),
]:
    xx, yy = clean_xy(x, y)
    ax.plot(xx/xscale, yy, marker=num_marker, ms=ms, lw=lw, color=color)

#ax.axvline(1, color='0.45', lw=1.1, ls='--')

ax.set_ylabel(r"$\langle n_{c,d} \rangle$", labelpad=2, fontsize=12)
ax.set_xlabel(r"$\lambda/\lambda_c$", fontsize=12, labelpad=3)

style_axis(ax)
ax.set_ylim(bottom=0)

ax.text(
    0.02, 0.96, '(e)',
    transform=ax.transAxes,
    va='top',
    fontsize=12,
    fontweight='bold'
)

# ============================================================
# (f) CD covariance
# ============================================================

ax = axes[1,1]

for y, color, marker, x in [
    (covariances0ab, blues[0], 'o', lambda_values1_user),
    (covariances1ab, blues[1], '^', lambda_values),
    (covariances2ab, blues[2], 's', lambda_values),
]:
    xx, yy = clean_xy(x, y)
    ax.plot(xx/xscale, yy, marker=num_marker, ms=ms, lw=lw, color=color)

ax.set_ylabel(r"$\langle P_c P_d \rangle$", labelpad=2, fontsize=12)

ax.set_ylim(bottom=-0.05, top=0.5)

ax.set_xlabel(r"$\lambda/\lambda_c$", fontsize=12, labelpad=3)

#ax.axvline(1, color='0.45', lw=1.1, ls='--')

style_axis(ax)

ax.text(
    0.02, 0.96, '(f)',
    transform=ax.transAxes,
    va='top',
    fontsize=12,
    fontweight='bold'
)

# ============================================================
# (g) CD binder
# ============================================================

ax = axes[1,2]

for y, color, marker, x in [
    (binder_cc0, reds[0], 'o', lambda_values1_user),
    (binder_cc1, reds[1], '^', lambda_values),
    (binder_cc2, reds[2], 's', lambda_values),
    (binder_dd0, blues[0], 'o', lambda_values1_user),
    (binder_dd1, blues[1], '^', lambda_values),
    (binder_dd2, blues[2], 's', lambda_values),
]:
    xx, yy = clean_xy(x, y)
    ax.plot(xx/xscale, yy, marker=num_marker, ms=ms, lw=lw, color=color)

# common crossing positions for red Binder curves
x_cross_c = common_crossing_x(
    lambda_values1_user, binder_cc0,
    lambda_values, binder_cc1,
    lambda_values, binder_cc2,
    search_window=(1.5, 2.1))

# common crossing positions for blue Binder curves
x_cross_d = common_crossing_x(
    lambda_values1_user, binder_dd0,
    lambda_values, binder_dd1,
    lambda_values, binder_dd2,
    search_window=(1.9, 2.35))

# dashed vertical crossing guides
ax.axvline(x_cross_c/xscale, color=reds[1], lw=1.2, ls='--')
ax.axvline(x_cross_d/xscale, color=blues[1], lw=1.2, ls='--')

#ax.axvline(1, color='0.45', lw=1.1, ls='--')

ax.set_ylabel(r"$\mathcal{B}^{max}_{c,d}$", labelpad=2, fontsize=12)

ax.set_xlabel(r"$\lambda/\lambda_c$", fontsize=12, labelpad=3)

ax.set_ylim(bottom=-0.08, top=0.35)

style_axis(ax)

ax.text(
    0.02, 0.96, '(g)',
    transform=ax.transAxes,
    va='top',
    fontsize=12,
    fontweight='bold'
)

# ============================================================
# (h) HEATMAP CD
# ============================================================

ax = axes[1,3]

im2 = ax.imshow(
    heatmap_cd,
    origin="lower",
    extent=[
        lambda_grid_cd.min()/xscale,
        lambda_grid_cd.max()/xscale,
        r_grid_cd.min(),
        r_grid_cd.max()
    ],
    aspect="auto",
    cmap="copper",  # same brown colourstyle as panel (d)
    interpolation="bicubic"
)

ax.set_ylabel(r"$r$", fontsize=12, labelpad=2)

ax.set_xlabel(r"$\lambda/\lambda_c$", fontsize=12, labelpad=3)
#ax.axvline(1, color='0.45', lw=1.1, ls='--')

ax.tick_params(direction="in", top=True, right=True)

ax.text(
    0.02, 0.96, '(h)',
    transform=ax.transAxes,
    va='top',
    fontsize=12,
    fontweight='bold'
)

cbar2 = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)
cbar2.ax.tick_params(labelsize=8)
cbar2.set_label(r"$B_c - B_d$", fontsize=10)

# ============================================================
# XTICKS
# ============================================================

for ax in axes[0, :4]:
    ax.tick_params(labelbottom=False)

for ax in axes[1, :4]:
    ax.set_xticks([0, 0.5, 1, 1.5])
    ax.set_xticklabels([0, 0.5, 1, 1.5])

# ============================================================
# CUSTOM TOP LEGEND
# ============================================================

legend_y_eps = 0.933
legend_y_ab  = 0.915
legend_y_c   = 0.900
legend_y_d   = 0.885

x_label = 0.305
x_start = 0.328
x_gap = 0.058
line_len = 0.042

# epsilon labels above the line columns
for i, lab in enumerate([
    r'$\epsilon=0.005$',
    r'$\epsilon=0.0125$',
    r'$\epsilon=0.025$',
    r'$\epsilon=0.05$',
]):
    fig.text(
        x_start + i * x_gap + line_len / 2,
        legend_y_eps,
        lab,
        ha='center',
        va='bottom',
        fontsize=8.5
    )

# left-side labels
fig.text(x_label, legend_y_ab, r'$a,b$', ha='right', va='center', fontsize=10)
fig.text(x_label, legend_y_c, r'$c$', ha='right', va='center', fontsize=10)
fig.text(x_label, legend_y_d, r'$d$', ha='right', va='center', fontsize=10)

# helper to draw legend line directly in figure coordinates
def fig_line(x0, y0, color, ls='-', lw_line=lw):
    line = Line2D(
        [x0, x0 + line_len],
        [y0, y0],
        transform=fig.transFigure,
        color=color,
        lw=lw_line,
        ls=ls,
        solid_capstyle='butt'
    )
    fig.add_artist(line)

# a,b row: numerical solid lines by epsilon
for i, col in enumerate(purple):
    fig_line(x_start + i * x_gap, legend_y_ab, col, ls='-', lw_line=lw)

# analytical theory dash-dot sample to the right of a,b row
x_theory = x_start + 4 * x_gap + 0.025
fig_line(x_theory, legend_y_ab, '0.25', ls='-.', lw_line=1.2)

fig.text(
    x_theory + line_len + 0.007,
    legend_y_ab,
    'Analytical',
    ha='left',
    va='center',
    fontsize=8.5
)

# c row: red numerical lines
for i, col in enumerate(reds):
    fig_line(x_start + (i + 1) * x_gap, legend_y_c, col, ls='-', lw_line=lw)

# d row: blue numerical lines
for i, col in enumerate(blues):
    fig_line(x_start + (i + 1) * x_gap, legend_y_d, col, ls='-', lw_line=lw)

fig.savefig("fig4_manuscript.pdf", bbox_inches='tight', dpi=600)

plt.show()