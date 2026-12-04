import numpy as np
import torch
from torch import exp, log
from scipy import optimize
from .aux import phi1func,dphi1dnfunc,phi2func,dphi2dnfunc, phi3func, dphi3dnfunc, uatt_moments
# Author: Elvis do A. Soares
# Github: @elvissoares
# Date: 2023-02-23
# Updated: 2026-12-04

" The hard-Spheres equation of state"
###############################################################
class HSEOS():
    def __init__(self,sigma=1.0,model='WBI'):
        self.sigma = sigma
        self.model = model

    def weigthed_densities(self,rho):
        self.n3 = rho*np.pi*self.sigma**3/6
        self.n2 = rho*np.pi*self.sigma**2
        self.n1 = rho*self.sigma/2
        self.n0 = rho

        self.phi1 = phi1func(self.n3)
        self.dphi1dn3 = dphi1dnfunc(self.n3)
        self.phi2 = phi2func(self.n3,model=self.model)
        self.dphi2dn3 = dphi2dnfunc(self.n3,model=self.model)
        self.phi3 = phi3func(self.n3,model=self.model)
        self.dphi3dn3 = dphi3dnfunc(self.n3,model=self.model)

    # the excess free enery density
    def betaf(self,rho):
        self.weigthed_densities(rho)
        return self.n0*self.phi1 + self.phi2*self.n1*self.n2 + self.phi3*self.n2**3
    
    # the excess chemical potential
    def betamu(self,rho):
        self.weigthed_densities(rho)
        dPhidn0 = self.phi1
        dPhidn1 = self.n2*self.phi2
        dPhidn2 = self.n1*self.phi2 + 3*self.n2**2*self.phi3
        dPhidn3 = self.n0*self.dphi1dn3 +(self.n1*self.n2)*self.dphi2dn3 + (self.n2**3)*self.dphi3dn3
        return dPhidn0+dPhidn1*self.sigma/2+dPhidn2*np.pi*self.sigma**2+dPhidn3*np.pi*self.sigma**3/6


def BHdiameter(kT,sigma=1.0,epsilon=1.0):
    kTstar = kT/epsilon
    return sigma*(1+0.2977*kTstar)/(1+0.33163*kTstar+1.0477e-3*kTstar**2)

" Modified Benedict-Webb-Rubin (MBWR) equation of state of the full LJ fluid"
# Residual Helmholtz energy per particle: A_r/(N eps) = sum_i a_i(T) rho^i/i + sum_i b_i(T) G_i(rho)   (eq. 5 of Johnson et al., 1993)
# The 32 linear parameters x_j enter a_i and b_i through the terms of Tables 5 and 6, written below as data.
# The parameters must be used with all their digits: the terms are large (up to 1e4) and cancel each other, and a set
# rounded to 4 significant figures (used in PyDFTlj up to 2026-12-04) shifts the liquid pressure by 0.02-0.06 and Tc from 1.313 to 1.318.

# Johnson, J. K., Zollweg, J. A., & Gubbins, K. E. (1993). The Lennard-Jones equation of state revisited.
# Molecular Physics, 78(3), 591-618, Table 10. https://doi.org/10.1080/00268979300100411
JZG1993 = (
    # x1-x5: second virial coefficient
    0.8623085097507421, 2.976218765822098, -8.402230115796038, 0.1054136629203555, -0.8564583828174598,
    # x6-x19: a_i coefficients (Table 5)
    1.582759470107601, 0.7639421948305453, 1.753173414312048, 2798.291772190376, -0.048394220260857657,
    0.9963265197721935, -36.98000291272493, 20.84012299434647, 83.05402124717285, -957.4799715203068,
    -147.7746229234994, 63.98607852471505, 16.03993673294834, 68.05916615864377,
    # x20-x32: b_i coefficients (Table 6)
    -2791.293578795945, -6.245128304568454, -8116.836104958410, 14.88735559561229, -10593.46754655084,
    -113.1607632802822, -8867.771540418822, -39.86982844450543, -4689.270299917261, 259.3535277438717,
    -2694.523589434903, -721.8487631550215, 172.1802063863269,
)

# May, H.-O., & Mausbach, P. (2012). Riemannian geometry study of vapor-liquid phase equilibria and supercritical behavior
# of the Lennard-Jones fluid. Physical Review E, 85(3), 031201. https://doi.org/10.1103/PhysRevE.85.031201
MAY2012 = (
    # x1-x5: second virial coefficient
    0.8623085097507421, 2.976218765822098, -8.402230115796038, 0.1054136629203555, -0.8564583828174598,
    # x6-x19: a_i coefficients (Table 5)
    1.44787318813706322, -0.310267527929454501, 3.26700773856663408, 4402.40210429518902, 0.0165375389359225696,
    7.42150201869250559, -40.7967106914122298, 16.4537825382141350, 12.8389071227935610, -1407.06580259642897,
    -33.2251738947705988, 17.8209627529619184, -331.646081795803070, 331.495131943892488,
    # x20-x32: b_i coefficients (Table 6)
    -4399.44711295106300, -3.05878673562233238, -12849.6469455607240, 9.96912508326940738, -16399.8349720621627,
    -256.926076715047884, -14588.020393359636, 88.3082960748521799, -6417.29842088150144, 121.307436784732417,
    -4461.88332740913756, -507.183302372831804, 37.2385794546305178,
)

MBWR_PARAMETERS = {'MBWR': JZG1993, 'NewMBWR': MAY2012}
xljMBWR, xljMay12 = JZG1993, MAY2012     # old names, kept for compatibility

# Terms of Tables 5 and 6: (i, j, k) adds x_j T*^k to a_i (or b_i); indices start at 0 (a_1 -> 0, x_1 -> 0)
A_TERMS = ((0, 0, 1), (0, 1, 0.5), (0, 2, 0), (0, 3, -1), (0, 4, -2),   # a1 = x1 T + x2 T^1/2 + x3 + x4/T + x5/T^2
           (1, 5, 1), (1, 6, 0), (1, 7, -1), (1, 8, -2),                # a2 = x6 T + x7 + x8/T + x9/T^2
           (2, 9, 1), (2, 10, 0), (2, 11, -1),                          # a3 = x10 T + x11 + x12/T
           (3, 12, 0),                                                  # a4 = x13
           (4, 13, -1), (4, 14, -2),                                    # a5 = x14/T + x15/T^2
           (5, 15, -1),                                                 # a6 = x16/T
           (6, 16, -1), (6, 17, -2),                                    # a7 = x17/T + x18/T^2
           (7, 18, -2))                                                 # a8 = x19/T^2
B_TERMS = ((0, 19, -2), (0, 20, -3),                                    # b1 = x20/T^2 + x21/T^3
           (1, 21, -2), (1, 22, -4),                                    # b2 = x22/T^2 + x23/T^4
           (2, 23, -2), (2, 24, -3),                                    # b3 = x24/T^2 + x25/T^3
           (3, 25, -2), (3, 26, -4),                                    # b4 = x26/T^2 + x27/T^4
           (4, 27, -2), (4, 28, -3),                                    # b5 = x28/T^2 + x29/T^3
           (5, 29, -2), (5, 30, -3), (5, 31, -4))                       # b6 = x30/T^2 + x31/T^3 + x32/T^4

def mbwr_parameters(model):
    try:
        return MBWR_PARAMETERS[model]
    except KeyError:
        raise ValueError(f"Unknown MBWR model '{model}'. Available: {', '.join(MBWR_PARAMETERS)}") from None

def _coefficients(terms, n, x, kTstar):
    c = [0.0]*n
    for i, j, k in terms:
        c[i] = c[i] + x[j]*kTstar**k
    return c

def acoef(kTstar, model='MBWR'):
    return _coefficients(A_TERMS, 8, mbwr_parameters(model), kTstar)

def bcoef(kTstar, model='MBWR'):
    return _coefficients(B_TERMS, 6, mbwr_parameters(model), kTstar)

def Gfunc(rhostar):
    gamma = 3.0
    F = exp(-gamma*rhostar**2)
    G = [-torch.expm1(-gamma*rhostar**2)/(2*gamma)]   # (1-F)/(2*gamma) without cancellation at low density
    for i in range(1,6):
        G.append(-(F*rhostar**(2*i)-(2*i)*G[i-1])/(2*gamma))
    return G

def dGfuncdrhos(rhostar):
    gamma = 3.0
    F = exp(-gamma*rhostar**2)
    dFdrhos = -2*gamma*rhostar*F
    G1 = -dFdrhos/(2*gamma)
    G2 = -(dFdrhos*rhostar**2+2*F*rhostar-2*G1)/(2*gamma)
    G3 = -(dFdrhos*rhostar**4+4*F*rhostar**3-4*G2)/(2*gamma)
    G4 = -(dFdrhos*rhostar**6+6*F*rhostar**5-6*G3)/(2*gamma)
    G5 = -(dFdrhos*rhostar**8+8*F*rhostar**7-8*G4)/(2*gamma)
    G6 = -(dFdrhos*rhostar**10+10*F*rhostar**9-10*G5)/(2*gamma)
    return [G1,G2,G3,G4,G5,G6]

def d2Gfuncdrhos(rhostar):
    gamma = 3.0
    F = exp(-gamma*rhostar**2)
    dFdrhos = -2*gamma*rhostar*F
    d2Fdrhos = 2*gamma*(-1+2*gamma*rhostar**2)*F
    G1 = -d2Fdrhos/(2*gamma)
    G2 = -(d2Fdrhos*rhostar**2+4*dFdrhos*rhostar+2*F-2*G1)/(2*gamma)
    G3 = -(d2Fdrhos*rhostar**4+8*dFdrhos*rhostar**3+12*F*rhostar**2-4*G2)/(2*gamma)
    G4 = -(d2Fdrhos*rhostar**6+12*dFdrhos*rhostar**5+30*F*rhostar**4-6*G3)/(2*gamma)
    G5 = -(d2Fdrhos*rhostar**8+16*dFdrhos*rhostar**7+56*F*rhostar**6-8*G4)/(2*gamma)
    G6 = -(d2Fdrhos*rhostar**10+20*dFdrhos*rhostar**9+90*F*rhostar**8-10*G5)/(2*gamma)
    return [G1,G2,G3,G4,G5,G6]

def d3Gfuncdrhos(rhostar):
    gamma = 3.0
    F = exp(-gamma*rhostar**2)
    dFdrhos = -2*gamma*rhostar*F
    d2Fdrhos = 2*gamma*(-1+2*gamma*rhostar**2)*F
    d3Fdrhos = 4*gamma**2*rhostar*(3-2*gamma*rhostar**2)*F
    G1 = -d3Fdrhos/(2*gamma)
    G2 = -(d3Fdrhos*rhostar**2+6*d2Fdrhos*rhostar+6*dFdrhos-2*G1)/(2*gamma)
    G3 = -(d3Fdrhos*rhostar**4+12*d2Fdrhos*rhostar**3+36*dFdrhos*rhostar**2+24*F*rhostar-4*G2)/(2*gamma)
    G4 = -(d3Fdrhos*rhostar**6+18*d2Fdrhos*rhostar**5+90*dFdrhos*rhostar**4+120*F*rhostar**3-6*G3)/(2*gamma)
    G5 = -(d3Fdrhos*rhostar**8+24*d2Fdrhos*rhostar**7+168*dFdrhos*rhostar**6+336*F*rhostar**5-8*G4)/(2*gamma)
    G6 = -(d3Fdrhos*rhostar**10+30*d2Fdrhos*rhostar**9+270*dFdrhos*rhostar**8+720*F*rhostar**7-10*G5)/(2*gamma)
    return [G1,G2,G3,G4,G5,G6]

" The Lennard Jones equation of state"

###############################################################
class LJEOS():
    def __init__(self,sigma=1.0,epsilon=1.0,model='MBWR'):
        self.sigma = sigma
        self.epsilon = epsilon
        self.model = model
        
    # the excess free enery density
    def fexc(self,rho,kT):
        kTstar = kT/self.epsilon
        rhostar = rho*self.sigma**3
        a = acoef(kTstar,self.model)
        b = bcoef(kTstar,self.model)
        G = Gfunc(rhostar)

        fLJ = a[0]*rhostar + a[1]*rhostar**2/2+ a[2]*rhostar**3/3+a[3]*rhostar**4/4+a[4]*rhostar**5/5+a[5]*rhostar**6/6+a[6]*rhostar**7/7 + a[7]*rhostar**8/8
        fLJ += b[0]*G[0]+b[1]*G[1]+b[2]*G[2]+b[3]*G[3]+b[4]*G[4]+b[5]*G[5]
        return self.epsilon*rho*fLJ

    # the excess chemical potential
    def muexc(self,rho,kT):
        kTstar = kT/self.epsilon
        rhostar = rho*self.sigma**3
        a = acoef(kTstar,self.model)
        b = bcoef(kTstar,self.model)
        G = Gfunc(rhostar)
        dGdrhos = dGfuncdrhos(rhostar)
        fLJ = a[0]*rhostar + a[1]*rhostar**2/2+ a[2]*rhostar**3/3+a[3]*rhostar**4/4+a[4]*rhostar**5/5+a[5]*rhostar**6/6+a[6]*rhostar**7/7 + a[7]*rhostar**8/8
        fLJ += b[0]*G[0]+b[1]*G[1]+b[2]*G[2]+b[3]*G[3]+b[4]*G[4]+b[5]*G[5]
        dfLJdrhostar = a[0] + a[1]*rhostar+ a[2]*rhostar**2+a[3]*rhostar**3+a[4]*rhostar**4+a[5]*rhostar**5+a[6]*rhostar**6 + a[7]*rhostar**7
        dfLJdrhostar += b[0]*dGdrhos[0]+b[1]*dGdrhos[1]+b[2]*dGdrhos[2]+b[3]*dGdrhos[3]+b[4]*dGdrhos[4]+b[5]*dGdrhos[5]
        return self.epsilon*(fLJ+rhostar*dfLJdrhostar)

     # the excess pressure
    def pexc(self,rho,kT):
        return (-self.fexc(rho,kT)+self.muexc(rho,kT)*rho)

    # the derivative of the excess pressure
    def dpexcdrho(self,rho,kT):
        kTstar = kT/self.epsilon
        rhostar = rho*self.sigma**3
        a = acoef(kTstar,self.model)
        b = bcoef(kTstar,self.model)
        dGdrhos = dGfuncdrhos(rhostar)
        d2Gdrhos = d2Gfuncdrhos(rhostar)
        dfLJdrhostar = a[0] + a[1]*rhostar+ a[2]*rhostar**2+a[3]*rhostar**3+a[4]*rhostar**4+a[5]*rhostar**5+a[6]*rhostar**6 + a[7]*rhostar**7
        dfLJdrhostar += b[0]*dGdrhos[0]+b[1]*dGdrhos[1]+b[2]*dGdrhos[2]+b[3]*dGdrhos[3]+b[4]*dGdrhos[4]+b[5]*dGdrhos[5]
        d2fLJdrhostar = a[1]+ 2*a[2]*rhostar+3*a[3]*rhostar**2+4*a[4]*rhostar**3+5*a[5]*rhostar**4+6*a[6]*rhostar**5 + 7*a[7]*rhostar**6
        d2fLJdrhostar += b[0]*d2Gdrhos[0]+b[1]*d2Gdrhos[1]+b[2]*d2Gdrhos[2]+b[3]*d2Gdrhos[3]+b[4]*d2Gdrhos[4]+b[5]*d2Gdrhos[5]
        return self.epsilon*(2*dfLJdrhostar+rhostar*d2fLJdrhostar)*rhostar

    # the derivative of the excess pressure
    def d2pexcdrho2(self,rho,kT):
        kTstar = kT/self.epsilon
        rhostar = rho*self.sigma**3
        a = acoef(kTstar,self.model)
        b = bcoef(kTstar,self.model)
        dGdrhos = dGfuncdrhos(rhostar)
        d2Gdrhos = d2Gfuncdrhos(rhostar)
        d3Gdrhos = d3Gfuncdrhos(rhostar)
        dfLJdrhostar = a[0] + a[1]*rhostar+ a[2]*rhostar**2+a[3]*rhostar**3+a[4]*rhostar**4+a[5]*rhostar**5+a[6]*rhostar**6 + a[7]*rhostar**7
        dfLJdrhostar += b[0]*dGdrhos[0]+b[1]*dGdrhos[1]+b[2]*dGdrhos[2]+b[3]*dGdrhos[3]+b[4]*dGdrhos[4]+b[5]*dGdrhos[5]
        d2fLJdrhostar = a[1]+ 2*a[2]*rhostar+3*a[3]*rhostar**2+4*a[4]*rhostar**3+5*a[5]*rhostar**4+6*a[6]*rhostar**5 + 7*a[7]*rhostar**6
        d2fLJdrhostar += b[0]*d2Gdrhos[0]+b[1]*d2Gdrhos[1]+b[2]*d2Gdrhos[2]+b[3]*d2Gdrhos[3]+b[4]*d2Gdrhos[4]+b[5]*d2Gdrhos[5]
        d3fLJdrhostar = 2*a[2]+6*a[3]*rhostar+12*a[4]*rhostar**2+20*a[5]*rhostar**3+30*a[6]*rhostar**4 + 42*a[7]*rhostar**5
        d3fLJdrhostar += b[0]*d3Gdrhos[0]+b[1]*d3Gdrhos[1]+b[2]*d3Gdrhos[2]+b[3]*d3Gdrhos[3]+b[4]*d3Gdrhos[4]+b[5]*d3Gdrhos[5]
        return self.epsilon*((3*d2fLJdrhostar+rhostar*d3fLJdrhostar)*rhostar+2*dfLJdrhostar+rhostar*d2fLJdrhostar)*self.sigma**3

    def f(self,rho,kT,l_de_Broglie=1.0):
        return kT*rho*(log(rho*l_de_Broglie**3)-1) + self.fexc(rho,kT)

    def mu(self,rho,kT,l_de_Broglie=1.0):
        return kT*log(rho*l_de_Broglie**3) + self.muexc(rho,kT)

    def p(self,rho,kT):
        return kT*rho + self.pexc(rho,kT)
        
    def dpdrho(self,rho,kT): 
        return kT + self.dpexcdrho(rho,kT)

    def d2pdrho2(self,rho,kT): 
        return self.d2pexcdrho2(rho,kT)

    def VLE(self,kTmin=0.62):
        return Calculate_VaporLiquidEquilibria(self,kTmin=kTmin)

    def coexistence(self,kT):
        return Calculate_Coexistence(self,kT)

    def spinodals(self,kT):
        return Calculate_Spinodals(self,kT)

    def critical_point(self):
        return Calculate_CriticalPoint(self)

" The Lennard-Jones equation of state with a mean-field correction for a cut (and shifted) potential"

###############################################################
class LJcutEOS(LJEOS):
    """Johnson-Zollweg-Gubbins EoS of the full LJ fluid plus a mean-field term for the cut potential,

        f = f_LJ + delta * rho^2 ,   delta in units of epsilon*sigma^3.

    correction = 'BH'      : delta = 2*pi*int_sigma^inf (u_cut - u_LJ) r^2 dr, the shift counted from sigma.
                             It is the bulk limit of the MMFA functional when only the mean-field term
                             is cut (case A1 of the LJTS study).
               = 'Johnson' : delta = 2*pi*int_0^inf (u_cut - u_LJ) r^2 dr, the shift counted from zero,
                             as proposed by Johnson, Zollweg and Gubbins (1993).
    For cutoff = 2.5*sigma with shift: delta = 1.03522 ('BH') and 1.06940 ('Johnson').
    """
    def __init__(self,sigma=1.0,epsilon=1.0,cutoff=2.5,shift_cutoff=True,model='MBWR',correction='BH'):
        super().__init__(sigma=sigma,epsilon=epsilon,model=model)
        self.cutoff = cutoff
        self.shift_cutoff = shift_cutoff
        self.correction = correction
        M2cut = uatt_moments(sigma,epsilon,cutoff,shift_cutoff)[0]
        M2full = uatt_moments(sigma,epsilon,None)[0]
        self.delta = 2*np.pi*(M2cut - M2full)
        if correction == 'Johnson':
            if shift_cutoff and cutoff is not None:
                xc = cutoff/sigma
                # the shift also acts on 0 < r < sigma
                self.delta += -2*np.pi*epsilon*sigma**3*4.0*(xc**-12 - xc**-6)/3
        elif correction != 'BH':
            raise ValueError(f"Unknown correction '{correction}'. Available: BH, Johnson")

    def fexc(self,rho,kT):
        return super().fexc(rho,kT) + self.delta*rho**2

    def muexc(self,rho,kT):
        return super().muexc(rho,kT) + 2*self.delta*rho

    def dpexcdrho(self,rho,kT):
        return super().dpexcdrho(rho,kT) + 2*self.delta*rho

    def d2pexcdrho2(self,rho,kT):
        return super().d2pexcdrho2(rho,kT) + 2*self.delta

" The PeTS equation of state for the LJ fluid truncated and shifted at 2.5 sigma"

# Reference: Heier, M., Stephan, S., Liu, J., Chapman, W. G., Hasse, H., & Langenbach, K. (2018). Equation of state for the Lennard-Jones truncated and shifted fluid with a cut-off radius of 2.5 sigma based on perturbation theory and its applications to interfacial thermodynamics. Molecular Physics, 116(15-16), 2083-2094. https://doi.org/10.1080/00268976.2018.1447153
apets = (0.690603404,1.189317012,1.265604153,-24.34554201,93.67300357,-157.8773415,96.93736697)
bpets = (0.664852128,2.10733079,-9.597951213,-17.37871193,30.17506222,209.3942909,-353.2743581)
cpets = (0.127112544,3.052785558)

def PeTSdiameter(kT,sigma=1.0,epsilon=1.0):
    return sigma*(1.0-cpets[0]*np.exp(-cpets[1]*epsilon/kT))

def _polyders(coefs,x,nder=3):
    "Value and first nder derivatives of the polynomial sum_i coefs[i]*x^i (Horner scheme)"
    out = []
    c = list(coefs)
    for n in range(nder+1):
        p = 0.0*x
        for ci in reversed(c):
            p = p*x + ci
        out.append(p)
        c = [i*ci for i,ci in enumerate(c)][1:]
        if len(c) == 0: c = [0.0]
    return out

_binom = ((1,),(1,1),(1,2,1),(1,3,3,1))

###############################################################
class PeTSEOS(LJEOS):
    """PeTS equation of state (Heier et al., 2018) with the same interface of LJEOS.

    a_res/kT = a_hs(eta)/kT + rho*[A1(eta)/T + A2(eta)/T^2], reduced units, with
    eta = pi*rho*d^3/6, d = 1 - c1*exp(-c2/T), a_hs/kT = (4 eta - 3 eta^2)/(1 - eta)^2,
    A1 = -2 pi I1(eta), A2 = -pi I2(eta)/[1 + (8 eta - 2 eta^2)/(1 - eta)^4].
    Valid only for the cut-off radius 2.5 sigma with shift.
    """
    def __init__(self,sigma=1.0,epsilon=1.0):
        self.sigma = sigma
        self.epsilon = epsilon
        self.model = 'PeTS'
        self.cutoff = 2.5*sigma
        self.shift_cutoff = True

    def diameter(self,kT):
        return PeTSdiameter(kT,sigma=self.sigma,epsilon=self.epsilon)

    # g = a_res/kT per particle as a function of eta, and its derivatives up to third order
    def _gders(self,eta,kTstar,c,nder=3):
        hs = [(4*eta-3*eta**2)/(1-eta)**2, (4-2*eta)/(1-eta)**3, (10-4*eta)/(1-eta)**4, (36-12*eta)/(1-eta)**5]
        I1 = _polyders(apets,eta,nder)
        I2 = _polyders(bpets,eta,nder)
        # Q = 1/[1 + (8 eta - 2 eta^2)/(1-eta)^4] = N/D with polynomials N and D
        N = _polyders((1.0,-4.0,6.0,-4.0,1.0),eta,nder)
        D = _polyders((1.0,4.0,4.0,-4.0,1.0),eta,nder)
        Q = []
        for n in range(nder+1):
            q = N[n]
            for k in range(1,n+1):
                q = q - _binom[n][k]*D[k]*Q[n-k]
            Q.append(q/D[0])
        g = []
        for n in range(nder+1):
            R = 0.0*eta   # derivative of order n of I2*Q
            for k in range(n+1):
                R = R + _binom[n][k]*I2[k]*Q[n-k]
            g.append(-2*np.pi*I1[n]/kTstar - np.pi*R/kTstar**2)   # B = A1/T + A2/T^2
        # dispersion term eta*B/c: derivative of order n is (n*B^(n-1) + eta*B^(n))/c
        return [hs[0] + eta*g[0]/c] + [hs[n] + (n*g[n-1] + eta*g[n])/c for n in range(1,nder+1)]

    def _eta(self,rho,kT):
        kTstar = kT/self.epsilon
        c = np.pi*(self.diameter(kT)/self.sigma)**3/6
        return rho*self.sigma**3*c, kTstar, c

    # the excess free enery density
    def fexc(self,rho,kT):
        eta, kTstar, c = self._eta(rho,kT)
        g = self._gders(eta,kTstar,c,nder=0)
        return kT*rho*g[0]

    # the excess chemical potential
    def muexc(self,rho,kT):
        eta, kTstar, c = self._eta(rho,kT)
        g = self._gders(eta,kTstar,c,nder=1)
        return kT*(g[0] + eta*g[1])

    # the derivative of the excess pressure
    def dpexcdrho(self,rho,kT):
        eta, kTstar, c = self._eta(rho,kT)
        g = self._gders(eta,kTstar,c,nder=2)
        return kT*(2*eta*g[1] + eta**2*g[2])

    # the second derivative of the excess pressure
    def d2pexcdrho2(self,rho,kT):
        eta, kTstar, c = self._eta(rho,kT)
        g = self._gders(eta,kTstar,c)
        return kT*c*self.sigma**3*(2*g[1] + 4*eta*g[2] + eta**2*g[3])

# Objective function to critical point
def objective_cr(x,eos):
    [rho,kT] = x
    # convert rho to tensor
    rho = torch.tensor(rho, dtype=torch.float64)
    return [eos.dpdrho(rho,kT).numpy(),eos.d2pdrho2(rho,kT).numpy()]

# Objective function to vapor-liquid equilibria
def objective(x,kT,eos):
    [rhov,rhol] = x
    rhov = torch.tensor(rhov, dtype=torch.float64)
    rhol = torch.tensor(rhol, dtype=torch.float64)
    return [eos.mu(rhol,kT).numpy()-eos.mu(rhov,kT).numpy(),eos.p(rhol,kT).numpy()-eos.p(rhov,kT).numpy()]

# Vapor-liquid equilibrium  
def Calculate_VaporLiquidEquilibria(eos,kTmin=0.62):
    rhoc, kTc, pc = Calculate_CriticalPoint(eos)
    kTarray = np.array([kTc])
    rhovarray = np.array([rhoc])
    rholarray = np.array([rhoc])
    p_pcsafteos = np.array([eos.p(torch.tensor(rhoc, dtype=torch.float64),kTc).numpy()])
    x = [0.8*rhoc,rhoc*1.2]
    rhol = rhoc
    kT = kTc
    while kT > kTmin*eos.epsilon:
        kT = kT - 0.001*(kTc-kTmin)
        sol = optimize.root(objective, x, args=(kT,eos),method='lm')
        [rhov,rhol] = sol.x
        x = sol.x
        kTarray=np.append(kTarray,kT)
        rhovarray=np.append(rhovarray,rhov)
        rholarray=np.append(rholarray,rhol)
        p_pcsafteos=np.append(p_pcsafteos,eos.p(torch.tensor(rhol, dtype=torch.float64),kT).numpy())
    return [rhoc,kTc,np.hstack((rhovarray[::-1],rholarray)),np.hstack((kTarray[::-1],kTarray)),np.hstack((p_pcsafteos[::-1],p_pcsafteos))] 

def Calculate_CriticalPoint(eos, guess=None):
    """Critical point (rhoc, kTc, pc) from dp/drho = d2p/drho2 = 0."""
    if guess is None:
        guess = [0.3/eos.sigma**3, 1.2*eos.epsilon]
    sol = optimize.root(objective_cr, guess, args=(eos), method='lm')
    rhoc, kTc = sol.x
    pc = float(eos.p(torch.tensor(rhoc, dtype=torch.float64), kTc))
    return rhoc, kTc, pc

def _spinodal_brackets(eos, kT, rhomax, npoints):
    "Grid, dp/drho on it and the indices i where dp/drho changes sign between i and i+1"
    rho = np.linspace(1e-4, rhomax, npoints)/eos.sigma**3
    dp = eos.dpdrho(torch.tensor(rho, dtype=torch.float64), kT).numpy()
    idx = np.where(np.sign(dp[1:]) != np.sign(dp[:-1]))[0]
    return rho, dp, idx

def Calculate_Spinodals(eos, kT, rhomax=1.1, npoints=4000):
    """Densities where dp/drho changes sign along the isotherm kT, in increasing order.
    Two values mean a single van der Waals loop; four or more mean multiple loops;
    none means a supercritical isotherm. rhomax is in units of 1/sigma^3.
    An unpaired change at the highest densities (a loss of stability that is not recovered below rhomax,
    outside the range of validity of the equation of state) is discarded."""
    dpdrho = lambda rho: float(eos.dpdrho(torch.tensor(rho, dtype=torch.float64), kT))
    rho, dp, idx = _spinodal_brackets(eos, kT, rhomax, npoints)
    idx = idx[:2*(len(idx)//2)]
    return np.array([optimize.brentq(dpdrho, rho[i], rho[i+1]) for i in idx])

def Calculate_Coexistence(eos, kT, rhomax=1.1, npoints=2000):
    """Vapor-liquid coexistence at a given temperature.
    Returns (rhov, rhol, p, mu). rhomax is in units of 1/sigma^3."""
    def val(fn, rho):
        return float(fn(torch.tensor(rho, dtype=torch.float64), kT))
    p = lambda rho: val(eos.p, rho)
    mu = lambda rho: val(eos.mu, rho)
    dpdrho = lambda rho: val(eos.dpdrho, rho)

    # 1. spinodals: sign changes of dp/drho along the isotherm
    rho, dp, idx = _spinodal_brackets(eos, kT, rhomax, npoints)
    if len(idx) < 2:
        if len(idx) == 0:
            raise ValueError(f"No van der Waals loop at kT = {kT}: temperature above the critical point.")
        raise ValueError("Spinodal outside the density range; change rhomax.")
    # an unpaired change at the highest densities bounds the liquid branch from above
    rho_upper = rho[idx[-1]] if len(idx) % 2 == 1 else rho[-1]
    idx = idx[:2*(len(idx)//2)]
    if len(idx) > 2:
        print(f"Warning: {len(idx)} spinodal points at kT = {kT}: the isotherm has more than one van der Waals loop. "
              "The coexistence is computed between the outermost branches.")
    i1, i2 = idx[0], idx[-1]
    rhos_v = optimize.brentq(dpdrho, rho[i1], rho[i1+1])   # vapor spinodal (pressure maximum)
    rhos_l = optimize.brentq(dpdrho, rho[i2], rho[i2+1])   # liquid spinodal (pressure minimum)
    pmax, pmin = p(rhos_v), p(rhos_l)

    # 2. densities of each branch at a given pressure
    rho_tiny = 1e-14/eos.sigma**3
    rhov_of_p = lambda P: optimize.brentq(lambda r: p(r) - P, rho_tiny, rhos_v, xtol=1e-16)
    rhol_of_p = lambda P: optimize.brentq(lambda r: p(r) - P, rhos_l, rho_upper, xtol=1e-16)

    # 3. pressure at which the chemical potentials are equal
    dmu = lambda P: mu(rhol_of_p(P)) - mu(rhov_of_p(P))
    plow = max(pmin, 0.0) + 1e-8*pmax
    phigh = min(pmax, p(rho_upper))*(1.0 - 1e-8)
    if phigh <= plow or dmu(plow)*dmu(phigh) > 0:
        raise ValueError(f"No direct coexistence between the outermost vapor and liquid branches at kT = {kT} "
                         f"({len(idx)} spinodal points): the equation of state is not reliable at this temperature.")
    pcoex = optimize.brentq(dmu, plow, phigh, xtol=1e-16, rtol=1e-13)

    rhov, rhol = rhov_of_p(pcoex), rhol_of_p(pcoex)
    return rhov, rhol, pcoex, mu(rhol)
