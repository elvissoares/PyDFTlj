import numpy as np
import torch
from torch import where, exp, sin, cos, sinc, log
from scipy.special import sici
# Author: Elvis do A. Soares
# Github: @elvissoares
# Date: 2022-05-05
# Update: 2026-12-02

def lj_potential(r,sigma,epsilon,rcut,shift_cutoff=False):
    if shift_cutoff:
        return np.where(r>rcut*sigma,0.0,4.0*epsilon*((sigma/r)**12-(sigma/r)**6)-4.0*epsilon*((sigma/rcut)**12-(sigma/rcut)**6))
    else:
        return np.where(r>rcut*sigma,0.0,4.0*epsilon*((sigma/r)**12-(sigma/r)**6))
        

def translationFT(kx,ky,kz,a):
    return exp(1.0j*(kx*a[0]+ky*a[1]+kz*a[2]))

" The weight functions of the FMT functional"

def w3FT(k,sigma=1.0):
    return (np.pi*sigma**3/6)*where(k*sigma<1e-6,1.0-(k*0.5*sigma)**2/10,3*(sin(k*0.5*sigma)-0.5*k*sigma*cos(k*0.5*sigma))/(k*0.5*sigma)**3)

def w2FT(k,sigma=1.0):
    return np.pi*sigma**2*sinc(0.5*sigma*k/np.pi)

" The Auxiliary functions of the FMT eos/functional"

## phi1(n3)*n0
def phi1func(eta):
   return -log(1-eta)

def dphi1dnfunc(eta):
    return 1/(1-eta)

## phi2(n3)*(n1*n2-n1vec*n2vec)
def phi2func(eta,model='WBI'):
    if model == 'RF' or model == 'WBI' or model == 'aRF' or model == 'aWBI':
        return 1/(1-eta)
    elif model == 'WBII' or model == 'aWBII':
        return where(eta<=1e-8,(1+ eta**2/9)/(1-eta), ((5 - eta)*eta + 2*(1-eta)*log(1-eta))/(3*eta*(1-eta)))
    
def dphi2dnfunc(eta,model='WBI'):
    if model == 'RF' or model == 'WBI' or model == 'aRF' or model == 'aWBI':
        return 1/(1-eta)**2
    elif model == 'WBII' or model == 'aWBII':
        return where(eta<=1e-8,(1+ 2*eta/9 + eta**2/18)/(1-eta)**2,-2*(eta - 3*eta**2 + (1-eta)**2*log(1-eta))/(3*eta**2*(1-eta)**2))

## phi3(n3)*(n2**3-3*n2*n2vec*n2vec)  
def phi3func(eta,model='WBI'):
    if model == 'RF' or model == 'aRF':
        return 1/(24*np.pi*(1-eta)**2)
    elif model == 'WBI' or model == 'aWBI':
        return where(eta<=1e-8,(1.0-2*eta/9-eta**2/18)/(24*np.pi*(1-eta)**2),(eta+(1-eta)**2*log(1-eta))/(36*np.pi*eta**2*(1-eta)**2))
    elif model == 'WBII' or model == 'aWBII':
        return where(eta<=1e-8,(1-4*eta/9+eta**2/18)/(24*np.pi*(1-eta)**2),-2*(eta + (eta-3)*eta**2+log(1-eta)*(1-eta)**2)/((3*eta**2)*24*np.pi*(1-eta)**2))
    
def dphi3dnfunc(eta,model='WBI'):
    if model == 'RF' or model == 'aRF':
        return 1/(12*np.pi*(1-eta)**3)
    elif model == 'WBI' or model == 'aWBI':
        return where(eta<=1e-8,(8/3-0.5*eta-0.1*eta**2)/(36*np.pi*(1-eta)**3),-(eta*(2-5*eta+eta**2)+2*(1-eta)**3*log(1-eta))/(36*np.pi*eta**3*(1-eta)**3))
    elif model == 'WBII' or model == 'aWBII':
        return where(eta<=1e-8,(7/3-eta/2+eta**2/10)/(36*np.pi*(1-eta)**3),(2*eta-5*eta**2+6*eta**3-eta**4 + 2*(1-eta)**3*log(1-eta))/(36*np.pi*eta**3*(1-eta)**3))


def uattFT_quadrature(K, sigma, epsilon, cutoff=None, shift_cutoff=False, h=0.01, rtail=10.0, block=4096):
    """Fourier transform of the attractive LJ potential (BH split at sigma) by radial quadrature.

    u_att(r) = 0                         for r < sigma
             = u_LJ(r) - s*u_LJ(rc)      for sigma < r < rc   (s = 1 if shift_cutoff else 0)
             = 0                         for r > rc
    With cutoff=None the full LJ potential is used: quadrature up to rtail*sigma
    plus the analytic transform of the -4*eps*(sigma/r)^6 tail beyond it.

    K: tensor with |k| on the grid. Returns a real tensor with the shape, dtype and device of K.
    The k = 0 value is analytic. No Lanczos factor should be applied to the result.
    """
    pi = np.pi

    # distinct values of q = k*sigma, in double precision
    q_all = K.detach().cpu().numpy().astype(np.float64).ravel()*sigma
    q, inverse = np.unique(q_all, return_inverse=True)
    inverse = inverse.reshape(-1)

    # upper limit of the quadrature and shift (reduced units, x = r/sigma)
    if cutoff is None:
        xmax, uc = float(rtail), 0.0
    else:
        xmax = float(cutoff)/sigma
        uc = 4.0*(xmax**-12 - xmax**-6) if shift_cutoff else 0.0

    # composite 4-point Gauss-Legendre rule on [1, xmax] with panels of width ~h
    npanels = max(1, int(np.ceil((xmax - 1.0)/h - 1e-9)))
    edges = np.linspace(1.0, xmax, npanels + 1)
    t, w = np.polynomial.legendre.leggauss(4)
    half = 0.5*(edges[1:] - edges[:-1])
    mid = 0.5*(edges[1:] + edges[:-1])
    x = (mid[:, None] + half[:, None]*t[None, :]).ravel()
    wx = (half[:, None]*w[None, :]).ravel()
    f = wx*(4.0*(x**-12 - x**-6) - uc)*x            # w_i u(x_i) x_i

    # u(q) = (4 pi/q) sum_i w_i u(x_i) x_i sin(q x_i), in blocks of q
    zero = (q == 0.0)
    qp = q[~zero]
    res = np.empty_like(qp)
    for i in range(0, qp.size, block):
        qb = qp[i:i+block]
        res[i:i+block] = 4.0*pi/qb*(np.sin(np.outer(qb, x)) @ f)

    if cutoff is None:
        # analytic transform of -4 x^-6 for x > R (repeated integration by parts)
        R = xmax
        s, c = np.sin(qp*R), np.cos(qp*R)
        Si = sici(qp*R)[0]
        I5 = (s/(4*R**4) + qp*c/(12*R**3) - qp**2*s/(24*R**2)
              - qp**3*c/(24*R) + qp**4/24*(0.5*pi - Si))
        res += -16.0*pi/qp*I5
        u0 = -32.0*pi/9.0
    else:
        u0 = 4.0*pi*(4.0*((1 - xmax**-9)/9 - (1 - xmax**-3)/3) - uc*(xmax**3 - 1)/3)

    out = np.empty_like(q)
    out[~zero] = res
    out[zero] = u0                                   # exact zeroth moment

    out = (epsilon*sigma**3)*out[inverse].reshape(tuple(K.shape))
    return torch.from_numpy(out).to(device=K.device, dtype=K.dtype)

def uatt_moments(sigma=1.0, epsilon=1.0, cutoff=None, shift_cutoff=False):
    """Analytic radial moments of the attractive LJ potential with the BH split at sigma.

    u_att(r) = u_LJ(r) - s*u_LJ(rc) for sigma < r < rc (s = 1 if shift_cutoff else 0), zero elsewhere.
    Returns (M2, M4) with M2 = int u_att r^2 dr and M4 = int u_att r^4 dr.
    Then u_att(k=0) = 4*pi*M2, a_mft = 2*pi*M2 and the mean-field gradient coefficient is -(2*pi/3)*M4.
    """
    if cutoff is None:
        M2, M4 = -8.0/9.0, -24.0/7.0
    else:
        xc = float(cutoff)/sigma
        uc = 4.0*(xc**-12 - xc**-6) if shift_cutoff else 0.0
        M2 = 4.0*((1 - xc**-9)/9 - (1 - xc**-3)/3) - uc*(xc**3 - 1)/3
        M4 = 4.0*((1 - xc**-7)/7 - (1 - xc**-1)) - uc*(xc**5 - 1)/5
    return epsilon*sigma**3*M2, epsilon*sigma**5*M4

" The Two Yukawa representation of LJ potential"

def YKFT(k,l,sigma=1.0):
    return 4*np.pi*sigma**3*where(k<=1e-6,(1+l)/l**2,(k*sigma*cos(k*sigma)+l*sin(k*sigma))/(k*sigma*(l**2+(k*sigma)**2)))

def YKcutoffFT(k,l,sigma=1.0,rc=5.0,shift_cutoff=False):
    if shift_cutoff:
        return YKFT(k,l,sigma=sigma) - 4*np.pi*sigma**3*np.exp(l-l*rc/sigma)*where(k<=1e-6,(1+l*rc/sigma)/l**2,(k*sigma*cos(k*rc)+l*sin(k*rc))/((k*sigma)**3+k*sigma*l**2)) - (np.exp(l-l*rc/sigma)/(rc/sigma))*(w3FT(k,sigma=2*rc)-w3FT(k,sigma=2*sigma))
    else:
        return YKFT(k,l,sigma=sigma) - 4*np.pi*sigma**3*np.exp(l-l*rc/sigma)*where(k<=1e-6,(1+l*rc/sigma)/l**2,(k*sigma*cos(k*rc)+l*sin(k*rc))/((k*sigma)**3+k*sigma*l**2))

def lj3dFT(k,sigma,epsilon,cutoff=None,shift_cutoff=False,model='BH'):
    if model == 'BH':
        r0 = sigma
        l = [2.544944560171331,15.464088962136259]
        eps = [-1.8577081618771705*epsilon,1.8577081618771705*epsilon]
    elif model == 'WCA':
        r0 = 2**(1/6)*sigma
        l = [2.771306422399706,29.424387814010043]
        eps = [-1.141496075706534*epsilon,0.141496075706534*epsilon]

    if cutoff == None:
        return eps[0]*YKFT(k,l[0],sigma=r0)+eps[1]*YKFT(k,l[1],sigma=r0) + (eps[0]+eps[1])*w3FT(k,sigma=2*r0)
    else:
        return eps[0]*YKcutoffFT(k,l[0],sigma=r0,rc=cutoff,shift_cutoff=shift_cutoff) + eps[1]*YKcutoffFT(k,l[1],sigma=r0,rc=cutoff,shift_cutoff=shift_cutoff) + (eps[0]+eps[1])*w3FT(k,sigma=2*r0)
