import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
                     'legend.fontsize': 8, 'figure.dpi': 120})

def save(fig, name):
    fig.savefig(f'{name}.png', dpi=300, bbox_inches='tight')
    fig.savefig(f'{name}.tif', dpi=600, bbox_inches='tight')
    plt.close(fig)
    print('saved', name)

def bwr():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('bwr', ['#0530ad', '#ffffff', '#ad0505'])

def gain(a, g):
    return np.sign(a)*np.abs(a)**g

# ---------------- Figure 1: dispersion ----------------
def fig_dispersion():
    d = np.load('mr_fd_dispersion.npz'); e = np.load('rev_ablate.npz')
    r2 = np.load('rev2_dispersion.npz')
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ax = axes[0]
    ax.semilogy(d['G'], d['err_cd2'], 'k-', lw=1.2, label='CD2')
    ax.semilogy(d['G'], d['err_cd4'], 'b--', lw=1.2, label='CD4')
    ax.semilogy(r2['G'], np.maximum(r2['cao17_0'], r2['cao17_45']), color='g', ls='-.', lw=1.2,
                label='optimized 17-point (Cao & Chen 2012)')
    ax.semilogy(r2['G'], r2['direct_0'], color='purple', ls=':', lw=1.6,
                label='direct 6th-order 2nd-derivative stencil')
    ax.semilogy(d['G'], d['err_cd6'], 'r-', lw=1.6, label='MR-WENO5 / WENO-JS5 (linear) = CD6 (product form)')
    ax.set_xlim(12, 2.5); ax.set_ylim(1e-5, 2)
    ax.set_xlabel('grid points per wavelength $G$'); ax.set_ylabel(r'$|\tilde{k}^2-k^2|/k^2$')
    ax.set_title('(a) Smooth-region dispersion error (second derivative)')
    ax.legend(loc='lower right', fontsize=7); ax.grid(alpha=0.3)
    ax = axes[1]
    ax.semilogy(e['G'], e['L2_JS'], 'b--', lw=1.4, label='WENO-JS5 (nonlinear)')
    ax.semilogy(e['G'], e['L2_MR'], 'r-', lw=1.6, label='MR-WENO5 (nonlinear)')
    ax.semilogy(e['G'], e['L2_linMR'], 'k:', lw=1.2, label='MR-WENO5 (linear weights) = CD6')
    ax.set_xlim(10.5, 2.5)
    ax.set_xlabel('grid points per wavelength $G$'); ax.set_ylabel('relative $L_2$ error of $D_w$')
    ax.set_title('(b) Ablation on a sine field (with extrema)')
    ax.legend(loc='lower right'); ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, 'fig_fd_dispersion')

# ---------------- Figure 2: homogeneous snapshots + gather ----------------
def fig_homo():
    d = np.load('mr_fd_homo_res_mr.npz')
    snaps, gather = d['snaps'], d['gather']
    dt = float(d['dt']); dx = 10.0
    ts = (0.05, 0.10, 0.15, 0.20)
    fig = plt.figure(figsize=(9.5, 6.2))
    vmax = np.abs(snaps).max()
    for i, t in enumerate(ts):
        ax = fig.add_subplot(2, 3, i+1)
        s = gain(snaps[i]/vmax, 3)
        im = ax.imshow(s, cmap=bwr(), vmin=-1, vmax=1, extent=[0, 610, 610, 0])
        ax.plot(305, 305, 'k*', ms=10)
        ax.set_title(f'({"abcd"[i]}) t = {t:.2f} s')
        ax.set_xlabel('x (m)'); ax.set_ylabel('z (m)')
        if i == 3:
            fig.colorbar(im, ax=ax, shrink=0.85, label='normalized amplitude (gain $\\gamma=3$)')
    nt = gather.shape[1]
    gn = gather/np.abs(gather).max()
    ax = fig.add_subplot(2, 3, 5)
    vraw = np.percentile(np.abs(gn), 99.5)
    im = ax.imshow(gn.T, cmap=bwr(), vmin=-vraw, vmax=vraw, aspect='auto',
                   extent=[0, 610, nt*dt, 0])
    ax.set_xlabel('x (m)'); ax.set_ylabel('t (s)')
    ax.set_title('(e) shot gather (raw amplitude)')
    fig.colorbar(im, ax=ax, shrink=0.85)
    ax = fig.add_subplot(2, 3, 6)
    g = gain(gn, 0.7)
    im = ax.imshow(g.T, cmap=bwr(), vmin=-1, vmax=1, aspect='auto',
                   extent=[0, 610, nt*dt, 0])
    ax.set_xlabel('x (m)'); ax.set_ylabel('t (s)')
    ax.set_title('(f) shot gather (power-law gain $\\gamma=0.7$)')
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    save(fig, 'fig_fd_homo')

# ---------------- Figure 3: homogeneous traces ----------------
def fig_traces():
    mr = np.load('mr_fd_homo_res_mr.npz'); js = np.load('mr_fd_homo_res_weno5.npz')
    offs = mr['offsets_m']; dt = float(mr['dt'])
    t = np.arange(mr['tr_num'].shape[1])*dt
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.6))
    for j, o in enumerate(offs):
        a = mr['tr_ana'][j]; n_ = mr['tr_num'][j]; s = js['tr_num'][j]
        pa, pn, ps = np.abs(a).max(), np.abs(n_).max(), np.abs(s).max()
        ax = axes[0, j]
        ax.plot(t, a/pa, 'k-', lw=1.2, label='analytical')
        ax.plot(t, n_/pn, 'r--', lw=1.0, label='MR-WENO5')
        ax.plot(t, s/ps, 'b:', lw=1.0, label='WENO-JS5')
        ax.set_xlim(0, 0.6); ax.set_title(f'r = {o:.0f} m')
        ax.set_xlabel('t (s)')
        if j == 0: ax.set_ylabel('normalized'); ax.legend(fontsize=7)
        ax = axes[1, j]
        ax.plot(t, (n_/pn - a/pa), 'r-', lw=0.9, label='MR-WENO5')
        ax.plot(t, (s/ps - a/pa), 'b--', lw=0.9, label='WENO-JS5')
        ax.set_xlim(0, 0.6); ax.set_xlabel('t (s)')
        if j == 0: ax.set_ylabel('trace error'); ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, 'fig_fd_traces')

# ---------------- Figures 4/5: salt & marm ----------------
def fig_complex(key, name, ts, f0, isnap, zoom):
    mr = np.load(f'mr_fd_{key}_res_mr.npz'); js = np.load(f'mr_fd_{key}_res_weno5.npz')
    v = mr['model']; dx = float(mr['dx']); dt = float(mr['dt']); siz, six = mr['src']
    nz, nx = v.shape
    ext = [0, nx*dx/1000, nz*dx/1000, 0]
    fig = plt.figure(figsize=(10.5, 8.6))
    ax = fig.add_subplot(3, 2, 1)
    im = ax.imshow(v, cmap='jet', extent=ext, aspect='auto')
    ax.plot(six*dx/1000, siz*dx/1000, 'w*', ms=13, mec='k')
    ax.set_title('(a) velocity model'); ax.set_ylabel('z (km)')
    fig.colorbar(im, ax=ax, label='m/s', shrink=0.85)
    for k, (tag, dat) in enumerate((('mr', mr), ('weno5', js))):
        sn = dat['snaps']; gth = dat['gather']
        i = 2 if tag == 'mr' else 3
        ax = fig.add_subplot(3, 2, i)
        s = sn[isnap]  # 对应 ts[isnap]
        s = gain(s/np.abs(s).max(), 1.5)
        im = ax.imshow(s, cmap=bwr(), vmin=-1, vmax=1, extent=ext, aspect='auto')
        lab = 'MR-WENO5' if tag == 'mr' else 'WENO-JS5'
        ax.set_title(f'({"b" if tag=="mr" else "c"}) snapshot at t = {ts[isnap]:.1f} s ({lab}, $f_0$={f0} Hz, gain $\\gamma=1.5$)')
        ax.set_ylabel('z (km)')
        fig.colorbar(im, ax=ax, shrink=0.85, label='normalized amplitude')
        ax = fig.add_subplot(3, 2, i+3)
        g = gain(gth/np.abs(gth).max(), 0.7)
        nt = gth.shape[1]
        im = ax.imshow(g.T, cmap=bwr(), vmin=-1, vmax=1, aspect='auto',
                       extent=[0, nx*dx/1000, nt*dt, 0])
        ax.set_title(f'({"d" if tag=="mr" else "e"}) common-shot gather ({lab}, gain $\\gamma=0.7$)')
        fig.colorbar(im, ax=ax, shrink=0.85, label='gained amplitude')
        ax.set_xlabel('x (km)'); ax.set_ylabel('t (s)')
        # 局部放大插图（显示频散噪声差异）
        x0, x1, t0_, t1_ = zoom
        axin = ax.inset_axes([0.52, 0.06, 0.44, 0.42])
        axin.imshow(g.T, cmap=bwr(), vmin=-1, vmax=1, aspect='auto',
                    extent=[0, nx*dx/1000, nt*dt, 0])
        axin.set_xlim(x0, x1); axin.set_ylim(t1_, t0_)
        axin.tick_params(labelsize=7)
        ax.indicate_inset_zoom(axin, edgecolor='k', lw=0.8)
    fig.tight_layout()
    save(fig, name)

# ---------------- Figure 6: Picard convergence ----------------
def fig_picard():
    d = np.load('rev_picard.npz', allow_pickle=True)
    log = d['log'][0]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    for ax, tag, name in ((axes[0], 'salt', 'Sigsbee2A'), (axes[1], 'marm', 'Marmousi2')):
        hist = log[tag]['hist']
        dw = 2*np.pi/4.0 if tag == 'salt' else 2*np.pi/1.5
        for iw, res in hist.items():
            iw = int(iw)
            res = np.asarray(res, dtype=float)
            res = np.where(res > 0, res, np.nan)   # 机器零不画
            ax.semilogy(np.arange(1, len(res)+1), res, 'o-', ms=4, lw=1.1,
                        label=f'f = {iw*dw/2/np.pi:.2f} Hz')
        ax.set_xlabel('Picard iteration $m$'); ax.set_ylabel(r'$\|P^{(m+1)}-P^{(m)}\|/\|P^{(m+1)}\|$')
        ax.set_title(f'({"ab"[tag=="marm"]}) {name} (MR-WENO5)')
        ax.set_xticks([1, 2, 3, 4, 5]); ax.legend(fontsize=7.5); ax.grid(alpha=0.3, which='both')
        ax.set_ylim(1e-14, 1e32)
    fig.tight_layout()
    save(fig, 'fig_fd_picard')

# ---------------- Figure 7: PML grazing test ----------------
def fig_pml():
    d = np.load('rev_pml.npz')
    offs = d['offsets']
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.semilogy(offs, d['local-v'], 'r-o', ms=4, lw=1.3, label='local-velocity calibration')
    ax.semilogy(offs, d['global-vmax'], 'b--s', ms=4, lw=1.1, label='global-$v_{\\max}$ calibration')
    ax.set_xlabel('offset from source (m)')
    ax.set_ylabel('relative error vs. reference')
    ax.set_title('Lateral-PML reflection test (water layer over sediment)')
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, 'fig_fd_pml')

# ---------------- Figure: formal convergence order ----------------
def fig_conv():
    d = np.load('rev2_conv.npz', allow_pickle=True)
    rows = d['rows'][0]
    hs = np.array([r[0] for r in rows if r[1] == 'cd6'])
    freqs = [10, 20, 30, 40]
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    styles = {'cd6': ('o', '--', 'CD6'), 'mr': ('s', '-', 'MR-WENO5')}
    colors = {10: 'k', 20: 'b', 30: 'g', 40: 'r'}
    for j, f in enumerate(freqs):
        for mode in ('cd6', 'mr'):
            e = np.array([r[2][j] for r in rows if r[1] == mode])
            mk, ls, lab = styles[mode]
            ax.loglog(hs, e, ls, marker=mk, ms=4.5, lw=1.2, color=colors[f],
                      label=f'{f} Hz, {lab}' if mode == 'cd6' else None,
                      mfc='none' if mode == 'cd6' else colors[f])
    # 参考斜率 h^6
    href = np.array([4.5, 22.0])
    eref = 3e-2*(href/10.0)**6
    ax.loglog(href, eref, 'k:', lw=1.2)
    ax.text(6.4, 4.2e-4, '$h^6$', fontsize=9)
    ax.set_xticks(hs); ax.set_xticklabels([f'{h:.0f}' for h in hs])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel('grid spacing $h$ (m)'); ax.set_ylabel('relative $L_2$ error')
    ax.set_title('Formal convergence test (homogeneous model)')
    ax.legend(fontsize=7.5, loc='lower right', title='CD6: open dashed; MR-WENO5: filled solid', title_fontsize=7)
    ax.grid(alpha=0.3, which='both')
    fig.tight_layout()
    save(fig, 'fig_fd_conv')

if __name__ == '__main__':
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which in ('all', 'disp'): fig_dispersion()
    if which in ('all', 'homo'): fig_homo(); fig_traces()
    if which in ('all', 'salt'): fig_complex('salt', 'fig_fd_salt', (1.0, 2.0, 3.0, 4.0), 5, 2, (0.5, 2.5, 2.6, 3.6))
    if which in ('all', 'marm'): fig_complex('marm', 'fig_fd_marm', (0.3, 0.6, 0.9, 1.2), 8, 3, (0.4, 2.0, 0.6, 1.2))
    if which in ('all', 'picard'): fig_picard()
    if which in ('all', 'pml'): fig_pml()
    if which in ('all', 'conv'): fig_conv()
