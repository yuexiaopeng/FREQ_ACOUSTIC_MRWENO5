# -*- coding: utf-8 -*-

  python fdfd_mrweno5.py dispersion           
  python fdfd_mrweno5.py homo [mr|weno5|cd6]   
  python fdfd_mrweno5.py salt [mr|weno5]       
  python fdfd_mrweno5.py marm [mr|weno5]      
  python fdfd_mrweno5.py synth <ckpt>         

import numpy as np, time, os, sys
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


EPS_MR = 1e-10
G12, G22 = 1.0/11.0, 10.0/11.0
G1, G2, G3 = 1.0/111.0, 10.0/111.0, 100.0/111.0
D_JS = (0.1, 0.6, 0.3)
EPS_JS = 1e-6

def mr_left_coeffs(vm2, vm1, v0, vp1, vp2):

    q2 = (-vm1 + 5*v0 + 2*vp1)/6.0
    q3 = (2*vm2 - 13*vm1 + 47*v0 + 27*vp1 - 3*vp2)/60.0
    # p1 = v0; p2 = (q2 - G12 v0)/G22; p3 = (q3 - G1 v0 - G2 p2)/G3
    cp2 = {-1: np.full_like(v0, -11.0/60.0), 0: np.full_like(v0, 49.0/60.0),
            1: np.full_like(v0, 22.0/60.0)}
    cp3 = {-2: np.full_like(v0, 222.0/6000.0), -1: np.full_like(v0, -1333.0/6000.0),
            0: np.full_like(v0, 4667.0/6000.0), 1: np.full_like(v0, 2777.0/6000.0),
            2: np.full_like(v0, -333.0/6000.0)}

    dm = v0 - vm1; dp = vp1 - v0
    beta1 = (0.5*(np.abs(dm) + np.abs(dp)))**2
    beta2 = (121.0/100.0)*(13.0/12.0*np.abs(vm1-2*v0+vp1)**2 + 0.25*np.abs(vm1-vp1)**2)
    beta3 = (2364263/1400000)*np.abs(vm2)**2 + (-69638033/5600000)*Rc(vm2,vm1) \
          + (741887/44800)*Rc(vm2,v0) + (-53250067/5600000)*Rc(vm2,vp1) \
          + (11238121/5600000)*Rc(vm2,vp2) + (424037849/16800000)*np.abs(vm1)**2 \
          + (-12061433/168000)*Rc(vm1,v0) + (363365951/8400000)*Rc(vm1,vp1) \
          + (-53250067/5600000)*Rc(vm1,vp2) + (37117427/672000)*np.abs(v0)**2 \
          + (-12061433/168000)*Rc(v0,vp1) + (741887/44800)*Rc(v0,vp2) \
          + (424037849/16800000)*np.abs(vp1)**2 + (-69638033/5600000)*Rc(vp1,vp2) \
          + (2364263/1400000)*np.abs(vp2)**2
    beta3 = np.abs(beta3)   
    tau = (0.5*(np.abs(beta3-beta1) + np.abs(beta3-beta2)))**2
    a1 = G1*(1.0 + tau/(EPS_MR+beta1)); a2 = G2*(1.0 + tau/(EPS_MR+beta2))
    a3 = G3*(1.0 + tau/(EPS_MR+beta3)); asum = a1+a2+a3
    w1, w2, w3 = a1/asum, a2/asum, a3/asum
    cL = {}
    cL[-2] = w3*cp3[-2]
    cL[-1] = w2*cp2[-1] + w3*cp3[-1]
    cL[ 0] = w1 + w2*cp2[0] + w3*cp3[0]
    cL[ 1] = w2*cp2[1] + w3*cp3[1]
    cL[ 2] = w3*cp3[2]
    return cL

def mr_coeffs(f, axis):
    sl = lambda k: np.roll(f, -k, axis=1 if axis=='x' else 0)
    cL = mr_left_coeffs(sl(-2), sl(-1), sl(0), sl(1), sl(2))
    d = mr_left_coeffs(sl(3), sl(2), sl(1), sl(0), sl(-1))
    cR = {3: d[-2], 2: d[-1], 1: d[0], 0: d[1], -1: d[2]}
    return cL, cR

def js_coeffs(f, axis):
    sl = lambda k: np.roll(f, -k, axis=1 if axis=='x' else 0)
    fm2, fm1, f0_, fp1, fp2, fp3 = sl(-2), sl(-1), sl(0), sl(1), sl(2), sl(3)
    b0 = 13/12*np.abs(fm2-2*fm1+f0_)**2 + 0.25*np.abs(fm2-4*fm1+3*f0_)**2
    b1 = 13/12*np.abs(fm1-2*f0_+fp1)**2 + 0.25*np.abs(fm1-fp1)**2
    b2 = 13/12*np.abs(f0_-2*fp1+fp2)**2 + 0.25*np.abs(3*f0_-4*fp1+fp2)**2
    a0 = D_JS[0]/(EPS_JS+b0)**2; a1 = D_JS[1]/(EPS_JS+b1)**2; a2 = D_JS[2]/(EPS_JS+b2)**2
    ss = a0+a1+a2; w0, w1, w2 = a0/ss, a1/ss, a2/ss
    cL = {-2: w0/3, -1: -7*w0/6 - w1/6, 0: 11*w0/6 + 5*w1/6 + w2/3,
           1: w1/3 + 5*w2/6, 2: -w2/6}
    b0r = 13/12*np.abs(fp1-2*fp2+fp3)**2 + 0.25*np.abs(fp1-4*fp2+3*fp3)**2
    b1r = 13/12*np.abs(f0_-2*fp1+fp2)**2 + 0.25*np.abs(f0_-fp2)**2
    b2r = 13/12*np.abs(fm1-2*f0_+fp1)**2 + 0.25*np.abs(3*fm1-4*f0_+fp1)**2
    a0 = D_JS[0]/(EPS_JS+b0r)**2; a1 = D_JS[1]/(EPS_JS+b1r)**2; a2 = D_JS[2]/(EPS_JS+b2r)**2
    ss = a0+a1+a2; w0, w1, w2 = a0/ss, a1/ss, a2/ss
    cR = {3: w0/3, 2: -7*w0/6 - w1/6, 1: 11*w0/6 + 5*w1/6 + w2/3,
          0: w1/3 + 5*w2/6, -1: -w2/6}
    return cL, cR

def mr_weights(f, axis):
    sl = lambda k: np.roll(f, -k, axis=1 if axis=='x' else 0)
    vm2, vm1, v0, vp1, vp2 = sl(-2), sl(-1), sl(0), sl(1), sl(2)
    Rc = lambda a, b: np.real(a*np.conj(b))
    dm = v0 - vm1; dp = vp1 - v0
    beta1 = (0.5*(np.abs(dm) + np.abs(dp)))**2
    beta2 = (121.0/100.0)*(13.0/12.0*np.abs(vm1-2*v0+vp1)**2 + 0.25*np.abs(vm1-vp1)**2)
    beta3 = (2364263/1400000)*np.abs(vm2)**2 + (-69638033/5600000)*Rc(vm2,vm1) \
          + (741887/44800)*Rc(vm2,v0) + (-53250067/5600000)*Rc(vm2,vp1) \
          + (11238121/5600000)*Rc(vm2,vp2) + (424037849/16800000)*np.abs(vm1)**2 \
          + (-12061433/168000)*Rc(vm1,v0) + (363365951/8400000)*Rc(vm1,vp1) \
          + (-53250067/5600000)*Rc(vm1,vp2) + (37117427/672000)*np.abs(v0)**2 \
          + (-12061433/168000)*Rc(v0,vp1) + (741887/44800)*Rc(v0,vp2) \
          + (424037849/16800000)*np.abs(vp1)**2 + (-69638033/5600000)*Rc(vp1,vp2) \
          + (2364263/1400000)*np.abs(vp2)**2
    beta3 = np.abs(beta3)
    tau = (0.5*(np.abs(beta3-beta1) + np.abs(beta3-beta2)))**2
    a1 = G1*(1.0 + tau/(EPS_MR+beta1)); a2 = G2*(1.0 + tau/(EPS_MR+beta2))
    a3 = G3*(1.0 + tau/(EPS_MR+beta3)); asum = a1+a2+a3
    return a1/asum, a2/asum, a3/asum

def cd6_coeffs(n):
    cLd = {-2: D_JS[0]/3, -1: -7*D_JS[0]/6 - D_JS[1]/6,
            0: 11*D_JS[0]/6 + 5*D_JS[1]/6 + D_JS[2]/3,
            1: D_JS[1]/3 + 5*D_JS[2]/6, 2: -D_JS[2]/6}
    cRd = {3: D_JS[0]/3, 2: -7*D_JS[0]/6 - D_JS[1]/6,
            1: 11*D_JS[0]/6 + 5*D_JS[1]/6 + D_JS[2]/3,
            0: D_JS[1]/3 + 5*D_JS[2]/6, -1: -D_JS[2]/6}
    one = np.ones(n)
    cL = {k: one*v for k, v in cLd.items()}
    cR = {k: one*v for k, v in cRd.items()}
    return cL, cR

class FDFD:
    def __init__(self, v, dx, npml, f0, t0=None, dt=1e-3, T=2.0, fmax=45.0,
                 src=None, sigma_src=1.5, local_pml=True, R=1e-6, alpha_shift=0.0):
        nz, nx = v.shape
        self.v0 = v; self.dx = dx; self.npml = npml
        self.nxt, self.nzt = nx+2*npml, nz+2*npml
        self.N = self.nxt*self.nzt
        self.v = np.pad(v, npml, mode='edge')
        self.f0 = f0; self.t0 = t0 if t0 else 1.2/f0
        self.dt = dt; self.T = T; self.nt = int(round(T/dt))
        self.dw = 2*np.pi/self.T
        self.fmax = fmax
        self.nw = int(np.ceil(2*np.pi*fmax/self.dw)) + 1
        self.alpha_shift = alpha_shift
        I, J = np.meshgrid(np.arange(self.nzt), np.arange(self.nxt), indexing='ij')
        self.I, self.J = I, J
        self.lin = (I + J*self.nzt)
        X = J*dx; Z = I*dx
        siz, six = src[0]+npml, src[1]+npml
        self.src = (siz, six)
        sig = sigma_src*dx
        g = np.exp(-((X-X[siz,six])**2+(Z-Z[siz,six])**2)/(2*sig**2))/(2*np.pi*sig**2)
        self.g = g.ravel(order='F')
        sx = np.zeros((self.nzt, self.nxt)); sz = np.zeros((self.nzt, self.nxt))
        np_ = 2
        Lx = npml*dx
        smax = -(np_+1)*np.log(R)/(2*Lx)   # sigma_max = smax * v_local（v 归一）
        for k in range(1, npml+1):
            sx[:, k-1] = ((npml-k+1)/npml)**np_; sx[:, self.nxt-k] = sx[:, k-1]
            sz[k-1, :] = ((npml-k+1)/npml)**np_; sz[self.nzt-k, :] = sz[k-1, :]
        if local_pml:
            sx = smax*self.v*sx; sz = smax*self.v*sz
        else:
            sx = smax*self.v.max()*sx; sz = smax*self.v.max()*sz
        self.sx = sx.ravel(order='F'); self.sz = sz.ravel(order='F')

    def build_Dw(self, p, mode):
        ops = {}
        for axis in ('x', 'z'):
            h = self.dx
            n = self.nxt if axis=='x' else self.nzt
            idx = self.J if axis=='x' else self.I
            mask = (idx >= 4) & (idx <= n-5)
            nd = self.lin[mask]; sh = self.nzt if axis=='x' else 1
            rows, cols = [], []
            for k in range(-4, 5):
                rows.append(nd); cols.append(nd + k*sh)
            rows = np.concatenate(rows); cols = np.concatenate(cols)
            nrow = nd.size
            vq = np.zeros(rows.size, dtype=complex)
            if mode == 'mr':
                cL, cR = mr_coeffs(p, axis)
            elif mode == 'weno5':
                cL, cR = js_coeffs(p, axis)
            else:
                cL, cR = cd6_coeffs(p.size)
                cL = {k: v.reshape(p.shape) for k, v in cL.items()}
                cR = {k: v.reshape(p.shape) for k, v in cR.items()}
            cA = {}
            z0 = np.zeros_like(p)
            for k in range(-2, 4):
                cA[k] = 0.5*(cL.get(k, z0) + cR.get(k, z0))
            shf = lambda cc: np.roll(cc, 1, axis=1 if axis=='x' else 0)
            for islot, k in enumerate(range(-4, 5)):
                s = slice(islot*nrow, (islot+1)*nrow)
                vq[s] = ((cA.get(k, z0) - shf(cA.get(k+1, z0)))/h)[mask].ravel()
            rb, cb, vb = [], [], []
            m4 = (idx >= 2) & (idx <= n-3) & ~mask
            nd4 = self.lin[m4]
            for off, cf in zip((-2,-1,1,2), (1/12,-2/3,2/3,-1/12)):
                rb.append(nd4); cb.append(nd4+off*sh); vb.append(np.full(nd4.size, cf/h))
            for edge in ([1], [n-2]):
                mm = np.isin(idx, edge); ndd = self.lin[mm]
                rb += [ndd, ndd]; cb += [ndd+sh, ndd-sh]
                vb += [np.full(ndd.size, 0.5/h), np.full(ndd.size, -0.5/h)]
            m0 = (idx == 0); nd0 = self.lin[m0]
            rb += [nd0, nd0, nd0]; cb += [nd0, nd0+sh, nd0+2*sh]
            vb += [np.full(nd0.size, -1.5/h), np.full(nd0.size, 2/h), np.full(nd0.size, -0.5/h)]
            m1 = (idx == n-1); nd1 = self.lin[m1]
            rb += [nd1, nd1, nd1]; cb += [nd1, nd1-sh, nd1-2*sh]
            vb += [np.full(nd1.size, 1.5/h), np.full(nd1.size, -2/h), np.full(nd1.size, 0.5/h)]
            rr = np.concatenate([rows] + rb); cc = np.concatenate([cols] + cb)
            vv = np.concatenate([vq] + vb)
            ops[axis] = sp.csr_matrix((vv, (rr, cc)), shape=(self.N, self.N))
        return ops['x'], ops['z']

    def solve(self, mode='mr', ckpt=None, n_pic_low=2, verbose=True):
        nw, N = self.nw, self.N
        iw0 = 1; P_freq = np.zeros((N, nw), dtype=complex); p_old = None
        if ckpt and os.path.exists(ckpt):
            d = np.load(ckpt)
            if int(d['done']) >= 1:
                iw0 = int(d['done']) + 1; P_freq = d['P_freq']
                p_old = P_freq[:, iw0-1].reshape((self.nzt, self.nxt), order='F')
                if verbose: print(f'  resume iw={iw0}')
        if mode == 'cd6':
            Dw0 = self.build_Dw(np.zeros((self.nzt, self.nxt)), 'cd6')
        t0_ = time.time()
        for iw in range(iw0, nw):
            w = iw*self.dw
            wc = w - 1j*self.alpha_shift if self.alpha_shift > 0 else w
            iEx = sp.diags(1.0/(1-1j*self.sx/wc)); iEz = sp.diags(1.0/(1-1j*self.sz/wc))
            W = np.sqrt(np.pi)*w**2/(2*(np.pi*self.f0)**3)*np.exp(-w**2/(4*(np.pi*self.f0)**2))*np.exp(-1j*w*self.t0)
            f_now = w/(2*np.pi)
            if f_now > 0.8*self.fmax:
                W = W*np.cos(np.pi/2*(f_now-0.8*self.fmax)/(0.2*self.fmax))**2
            rhs = W*self.g
            n_pic = n_pic_low if (iw <= 3 and mode != 'cd6') else 1
            for _ in range(n_pic):
                if mode == 'cd6':
                    Dwx, Dwz = Dw0
                elif p_old is None:
                    Dwx, Dwz = self.build_Dw(np.zeros((self.nzt, self.nxt)), 'cd6')
                else:
                    Dwx, Dwz = self.build_Dw(p_old, mode)
                M = (sp.diags((wc**2)*np.ones(N)/(self.v.ravel(order='F')**2))
                     + iEx@Dwx@iEx@Dwx + iEz@Dwz@iEz@Dwz).tocsr()
                pf = spsolve(M, rhs)
                p_old = pf.reshape((self.nzt, self.nxt), order='F')
            P_freq[:, iw] = pf
            if verbose and (iw % 10 == 0 or iw == nw-1):
                print(f'  iw={iw}/{nw-1}  {time.time()-t0_:.0f}s', flush=True)
                if ckpt: np.savez(ckpt, P_freq=P_freq, done=iw)
        if verbose: print(f'  freq loop done, {time.time()-t0_:.1f}s')
        return P_freq

    def synth(self, P_freq):
        nt = self.nt
        P_full = np.zeros((self.N, nt), dtype=complex)
        P_full[:, :self.nw] = P_freq
        P_full[:, nt-1:nt-self.nw:-1] = np.conj(P_freq[:, 1:self.nw])
        P_time = np.real(np.fft.ifft(P_full, axis=1))*(nt/self.T)
        if self.alpha_shift > 0:
            P_time = P_time*np.exp(self.alpha_shift*np.arange(nt)*self.dt)
        return P_time.reshape((self.nzt, self.nxt, nt), order='F')

def run_dispersion():

    print('--- ---')
    cL, cR = mr_coeffs(np.ones((16, 16), dtype=complex), 'x')   
    z16 = np.zeros((16, 16))
    cA = {k: 0.5*(cL.get(k, z16)+cR.get(k, z16)) for k in range(-2, 4)}
    # D 的系数: D f_i = sum_m c_m f_{i+m}, c_m = cA_m(i) - cA_{m+1}(i-1)
    cd6_ref = {-3: -1/60, -2: 9/60, -1: -45/60, 0: 0.0, 1: 45/60, 2: -9/60, 3: 1/60}
    maxerr = 0.0
    for m in range(-3, 4):
        cm = (cA.get(m, z16) - np.roll(cA.get(m+1, z16), 1, axis=1))[8, 8] if m < 3 else 0
        if m == 3:
            cm = cA.get(3, z16)[8, 8]
        maxerr = max(maxerr, abs(cm - cd6_ref[m]))
    print(f' = {maxerr:.3e}')
    th = np.linspace(1e-4, np.pi, 4001)
    sym = lambda t, a1, a2, a3: 2*(a1*np.sin(t) + a2*np.sin(2*t) + a3*np.sin(3*t))
    k2 = lambda ks, t: (ks/t)**2
    G = 2*np.pi/th
    err_cd6 = np.abs(k2(sym(th, 45/60, -9/60, 1/60), th) - 1)
    err_cd4 = np.abs(k2(sym(th, 2/3, -1/12, 0), th) - 1)
    err_cd2 = np.abs(k2(np.sin(th)/1.0*1.0, th) - 1)  # k~ = sinθ → k~/θ
    err_cd2 = np.abs((np.sin(th)/th)**2 - 1)
    for Gv in (3, 4, 6, 8):
        i = np.argmin(np.abs(G - Gv))
        print(f'  G={Gv}: CD2 {err_cd2[i]:.3e} | CD4 {err_cd4[i]:.3e} | MR=CD6 {err_cd6[i]:.3e}')
    np.savez('mr_fd_dispersion.npz', G=G, err_cd2=err_cd2, err_cd4=err_cd4, err_cd6=err_cd6)

    print('--- ---')
    print('  f=sin(θx)，D_w f ')
    res = {}
    for tag, fun in (('MR', mr_coeffs), ('JS', js_coeffs), ('CD6', None)):
        errs, Gs = [], []
        for Gv in np.linspace(3, 12, 37):
            thv = 2*np.pi/Gv
            n = 256
            i0 = np.arange(n)
            f1d = np.sin(thv*i0)[None, :].astype(complex)
            if fun is None:
                cL_, cR_ = cd6_coeffs(n)
                cL_ = {k: v[None, :].repeat(1, 0) for k, v in cL_.items()}
                cR_ = {k: v[None, :].repeat(1, 0) for k, v in cR_.items()}
            else:
                cL_, cR_ = fun(f1d, 'x')
            z1 = np.zeros((1, n), dtype=complex)
            cA_ = {k: 0.5*(cL_.get(k, z1)+cR_.get(k, z1)) for k in range(-2, 4)}
            fh = sum(cA_.get(k, z1)*np.roll(f1d, -k, axis=1) for k in range(-2, 4))
            fh_m = sum(np.roll(cA_.get(k, z1), 1, axis=1)*np.roll(f1d, -(k-1), axis=1) for k in range(-2, 4))
            Df = fh - fh_m
            ex = thv*np.cos(thv*i0)[None, :]
            msk = np.zeros((1, n), bool); msk[:, 8:-8] = True   
            errs.append(np.linalg.norm(Df[msk]-ex[msk])/np.linalg.norm(ex[msk])); Gs.append(Gv)
        res[tag] = (np.array(Gs), np.array(errs))
        e4 = errs[np.argmin(np.abs(np.array(Gs)-4))]; e6 = errs[np.argmin(np.abs(np.array(Gs)-6))]
        print(f'  {tag}: G=4 {e4:.3e}, G=6 {e6:.3e}')
    np.savez('mr_fd_extremum.npz', G=res['MR'][0], err_mr=res['MR'][1],
             err_js=res['JS'][1], err_cd6=res['CD6'][1])

def run_homo(mode):
    from scipy.special import hankel2
    dx = 10.0; nxi = nzi = 61; npml = 12
    v = 3000.0*np.ones((nzi, nxi))
    fd = FDFD(v, dx, npml, f0=25.0, dt=1e-3, T=2.0, fmax=45.0,
              src=(nzi//2, nxi//2), local_pml=False)
    ckpt = f'mr_fd_homo_{mode}.npz'
    P_freq = fd.solve(mode, ckpt=ckpt)
    P3 = fd.synth(P_freq)
    siz, six = fd.src
    offsets = np.array([8, 14, 20, 26])   # r = 80,140,200,260 m
    tr_num = []; tr_ana = []; stats = []
    nfreq = fd.nw
    for o in offsets:
        r = o*dx
        tr_num.append(P3[siz, six+o, :].copy())
        Pa = np.zeros(nfreq, dtype=complex)
        for iw in range(1, nfreq):
            w = iw*fd.dw
            W = np.sqrt(np.pi)*w**2/(2*(np.pi*fd.f0)**3)*np.exp(-w**2/(4*(np.pi*fd.f0)**2))*np.exp(-1j*w*fd.t0)
            f_now = w/(2*np.pi)
            if f_now > 0.8*fd.fmax:
                W = W*np.cos(np.pi/2*(f_now-0.8*fd.fmax)/(0.2*fd.fmax))**2
            sig = 1.5*dx
            Pa[iw] = 1j/4*W*hankel2(0, w*r/3000.0)*np.exp(-0.5*(sig*w/3000.0)**2)
        nt = fd.nt
        Pf = np.zeros(nt, dtype=complex); Pf[:nfreq] = Pa
        Pf[nt-1:nt-nfreq:-1] = np.conj(Pa[1:nfreq])
        pa = np.real(np.fft.ifft(Pf))*(nt/fd.T)
        tr_ana.append(pa)
        Pn = P_freq[(six+o)*fd.nzt+siz, 1:nfreq]
        m = np.abs(Pn) > 1e-3*np.max(np.abs(Pn))
        amp_err = np.abs(np.abs(Pn[m])-np.abs(Pa[1:nfreq][m]))/np.abs(Pa[1:nfreq][m])
        ph_err = np.abs(np.angle(Pn[m]*np.conj(Pa[1:nfreq][m])))
        stats.append((r, amp_err.mean(), amp_err.max(), ph_err.mean(), ph_err.max()))
    np.savez(f'mr_fd_homo_res_{mode}.npz',
             tr_num=np.array(tr_num), tr_ana=np.array(tr_ana),
             offsets_m=offsets*dx, dt=fd.dt, stats=np.array(stats),
             snaps=np.stack([P3[npml:npml+nzi, npml:npml+nxi, int(t/fd.dt)]
                             for t in (0.05, 0.10, 0.15, 0.20)]),
             gather=P3[siz, npml:npml+nxi, :].copy())
    print(f'[{mode}] offset  ampMean  ampMax  phMean  phMax')
    for s in stats: print(f'  {s[0]:5.0f}  {s[1]:.2e} {s[2]:.2e} {s[3]:.2e} {s[4]:.2e}')
    print('saved', f'mr_fd_homo_res_{mode}.npz')

def load_salt_model():
    from scipy.io import loadmat
    from scipy.ndimage import gaussian_filter
    d = loadmat('sigsbee2A_2d.mat')
    v_full = np.asarray(d['v'], dtype=np.float64)   # (z=1201, x=3201) @7.62 m
    dec = 6; dx = 7.62*dec                       
    v_dec = v_full[::dec, ::dec]
    ix0, ix1 = int(round(8000/dx)), int(round(16000/dx))
    iz0, iz1 = int(round(0/dx)), int(round(6000/dx))
    v = gaussian_filter(v_dec[iz0:iz1+1, ix0:ix1+1], 1.5)
    src = (int(round(46/dx)), int(round(12000/dx)) - ix0)
    return v, dx, src

def run_salt(mode, alpha=1.0):
    v, dx, src = load_salt_model()
    print(f' {v.shape}, v: {v.min():.0f}~{v.max():.0f} m/s')
    tag = f'{mode}' if alpha == 1.0 else f'{mode}_a{alpha:g}'
    fd = FDFD(v, dx, 16, f0=5.0, dt=4e-3, T=4.0, fmax=10.0,
              src=src, local_pml=True, alpha_shift=alpha)
    P_freq = fd.solve(mode, ckpt=f'mr_fd_salt_{tag}.npz')
    P3 = fd.synth(P_freq)
    npml = fd.npml
    np.savez(f'mr_fd_salt_res_{tag}.npz',
             model=v, dx=dx, dt=fd.dt, src=src,
             snaps=np.stack([P3[npml:-npml, npml:-npml, min(int(t/fd.dt), P3.shape[2]-1)]
                             for t in (1.0, 2.0, 3.0, 4.0)]),
             gather=P3[src[0], npml:-npml, :].copy())
    print('saved', f'mr_fd_salt_res_{tag}.npz')

def load_marm_model():
    from scipy.io import loadmat
    from scipy.ndimage import gaussian_filter
    d = loadmat('marm2vp.mat')
    key = [k for k in d.keys() if not k.startswith('_')][0]
    v_full = np.asarray(d[key], dtype=np.float64)   
    dec = 20; dx = 1.25*dec                         
    v_dec = v_full[::dec, ::dec]
    ix0, ix1 = int(round(7000/dx)), int(round(11500/dx))
    iz0, iz1 = 0, int(round(2500/dx))
    v = gaussian_filter(v_dec[iz0:iz1+1, ix0:ix1+1], 1.5)
    if v.max() < 100.0:                           
        v = v*1000.0                              
    src = (int(round(50/dx)), int(round(9240/dx)) - ix0)
    return v, dx, src

def run_marm(mode):
     v, dx, src = load_marm_model()
    print(f' {v.shape}, v: {v.min():.0f}~{v.max():.0f} m/s')
    fd = FDFD(v, dx, 16, f0=8.0, dt=4e-3, T=1.5, fmax=16.0,
              src=src, local_pml=True, alpha_shift=0.0)
    P_freq = fd.solve(mode, ckpt=f'mr_fd_marm_{mode}.npz')
    P3 = fd.synth(P_freq)
    npml = fd.npml
    np.savez(f'mr_fd_marm_res_{mode}.npz',
             model=v, dx=dx, dt=fd.dt, src=src,
             snaps=np.stack([P3[npml:-npml, npml:-npml, int(t/fd.dt)]
                             for t in (0.3, 0.6, 0.9, 1.2)]),
             gather=P3[src[0], npml:-npml, :].copy())
    print('saved', f'mr_fd_marm_res_{mode}.npz')

if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'dispersion'
    mode = sys.argv[2] if len(sys.argv) > 2 else 'mr'
    if what == 'dispersion':
        run_dispersion()
    elif what == 'homo':
        run_homo(mode)
    elif what == 'salt':
        alpha = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
        run_salt(mode, alpha)
    elif what == 'marm':
        run_marm(mode)
    else:
        print('unknown:', what)
