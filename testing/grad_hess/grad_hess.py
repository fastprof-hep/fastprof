from fastprof import Model, Data, Profiler
import numpy as np
import scipy

# Utility function to print out numerical results and theory references
def print_results(prefix, qty, theo1 = None, theo2 = None) :
  print('@ ' + prefix)
  print('------------')
  print('@SLLS', str(qty).replace('\n', '\n@SLLS '))
  if theo1 is not None :
    print('!Theo', str(theo1).replace('\n', '\n!Theo '))
    if np.isclose(qty, theo1, atol=1E-6).all() :
      print('OK')
    else :
      print('** Mismatch *********************')
      print(np.isclose(qty, theo1, atol=1E-6))
  if theo2 is not None :
    print('!TAlt', str(theo2).replace('\n', '\n!TAlt '))
    if np.isclose(qty, theo2, atol=1E-6).all() :
      print('OK')
    else :
      print('** Mismatch *********************')
      print(np.isclose(qty, theo2, atol=1E-6))
  print()

# First test : gradient and Hessian in a two-bin example
# -------------------------------------------------------

model = Model.create('examples/high_stats_two_bins.json')
data = Data(model).load('examples/high_stats_two_bins.json')
model.use_linear_nps = True
prof = Profiler(data)

print_results('Gradient', str(prof.gradient(model.ref_pars)))
print_results('Hessian' , str(prof.hessian (model.ref_pars)))


# Second test : detailed Hessian computation for a 1-bin example
# --------------------------------------------------------------

# Define the model
model_name = 'examples/counting_sb_systs.json'
model = Model.create(model_name)
data = Data(model).load(model_name)
model.use_linear_nps = True
data.counts = np.array([ 7 ]) # Asimov is at 5, move away from it to get interesting NP pulls
data.aux_obs = np.array([1, -1]) # Check effect of constraints away from 0 as well
hypo = model.ref_pars
# hypo.np_values[0] = 0.2
# hypo.np_values[1] = 0.2

# Utility function to extract model parameters
def model_inputs(model, hypo) :
  s_nom = model.nominal_yields[0][0]*hypo['nsig'] # signal, bin 0
  b_nom = model.nominal_yields[1][0]*model.nps['np_bkg'].nominal_value # bkg, bin 0
  s = s_nom * dNds(model, hypo)
  b = b_nom * (1 + hypo['np_bkg']*model.impacts[1][0][1])
  eps = model.impacts[0][0][0]
  sib = b*model.impacts[1][0][1]
  return s,b,eps,sib

# Utility function to extract data parameters
def data_inputs(data) :
  n = data.counts[0]
  ae = data.aux_obs[0]
  ab = data.aux_obs[1]
  return n,ae,ab

# Theory reference for n_tot (expected bin yields)
def theo_ns(model, hypo) :
  s,b,eps,sib = model_inputs(model, hypo)
  return np.array([ s, b ])

# Theory reference for n_tot (total expected bin yield)
def theo_n(model, hypo) :
  return theo_ns(model,hypo).sum()

# Theory reference for dN/ds (derivative of the expected bin yield wrt the signal yield POI)
def dNds(model, hypo) :
  return (1 + model.impacts[0][0][0]*hypo['np_eff'])

# Theory reference for the profiled values of the NPs
def theo_th(model, data, hypo) :
  s,b,eps,sib = model_inputs(model, hypo)
  n, ae, ab = data_inputs(data)
  ae = ae - hypo.np_values[0]
  ab = ab - hypo.np_values[1]
  denom = (s+b)**2 + n*(s**2*eps**2 + sib**2)
  th_eps = (s*eps*(s+b)*(n - (s+b)) + ((s+b)**2 + n*sib**2)*ae      - n*s*eps*sib*ab)/denom
  th_b   =   (sib*(s+b)*(n - (s+b)) + ((s+b)**2 + n*s**2*eps**2)*ab - n*s*eps*sib*ae)/denom
  return np.array([th_eps,th_b]) + hypo.np_values

# Theory reference for P,Q matrices
def theo_pq(model, data, hypo) :
  s,b,eps,sib = model_inputs(model, hypo)
  n, ae, ab = data_inputs(data)
  delta = np.array([ s*eps, sib ])/(s+b)
  p = n*np.tensordot(delta, delta, axes=0)
  q = (n - (s+b))*delta
  return np.identity(2) + p, q + (data.aux_obs - hypo.np_values)

# Theory reference for the profiled values of the NPs
def theo_th_alt(model, data, hypo) :
  p,q = theo_pq(model, data, hypo)
  return scipy.linalg.solve(p, q, assume_a = 'sym') + hypo.np_values

# Theory reference for the gradient of the NLL (dlambda/ds)
def theo_grad(model, data, hypo) :
  s,b,eps,sib = model_inputs(model, hypo)
  n, ae, ab = data_inputs(data)
  N = theo_n(model, hypo)
  dnds = dNds(model, hypo)
  return 2*dnds*(1 - n/N)

# Theory reference for the derivatives of the profiled NPs (dth_hat/ds)
def theo_dth(model, data, hypo) :
  s,b,eps,sib = model_inputs(model, hypo)
  n, ae, ab = data_inputs(data)
  dn = n - (s+b)
  ae = ae - hypo.np_values[0]
  ab = ab - hypo.np_values[1]
  num_eps = s*eps*(s+b)*dn + ((s+b)**2 + n*sib**2)*ae      - n*s*eps*sib*ab
  num_b   =   sib*(s+b)*dn + ((s+b)**2 + n*s**2*eps**2)*ab - n*s*eps*sib*ae
  denom = (s+b)**2 + n*(s**2*eps**2 + sib**2)
  ddenom = 2*(s+b + n*s*eps**2)
  dth_eps = (eps*(2*s+b)*dn - s*eps*(s+b) + 2*(s+b)*ae   - n*eps*sib*ab)/denom - num_eps*ddenom/denom**2
  dth_b   = (sib*(n - 2*(s+b)) + 2*(s+b + n*s*eps**2)*ab - n*eps*sib*ae)/denom - num_b*ddenom/denom**2
  return np.array([dth_eps,dth_b])

# Theory reference for the derivatives of the profiled NPs (dth_hat/ds), from an intermediate SLLS formula
def theo_dth_alt(model, data, hypo) :
  s,b,eps,sib = model_inputs(model, hypo)
  n, ae, ab = data_inputs(data)
  dn = n - (s+b)
  th_hat = theo_th(model, data, hypo)
  p, q  = theo_pq(model, data, hypo)
  dp, dq = theo_dp_dq(model, data, hypo)
  return np.linalg.inv(p) @ (-dp @ th_hat + dq)

# Theory reference for the dP, dQ components of dth
def theo_dp_dq(model, data, hypo) :
  s,b,eps,sib = model_inputs(model, hypo)
  n, ae, ab = data_inputs(data)
  delta = np.array([ s*eps, sib ])/(s+b)
  epsV = np.array([ eps, 0 ])
  dn = n - (s+b)
  p = n/(s+b)**3 * np.array([[2*s*b*eps**2, eps*sib*(b-s)],[eps*sib*(b-s), -2*sib**2]])
  q = -n/(s+b)*delta + (n/(s+b) - 1)*epsV
  return p,q.T

# Theory reference for the dP, dQ components of dth
def theo_hess(model, data, hypo) :
  s,b,eps,sib = model_inputs(model, hypo)
  n, ae, ab = data_inputs(data)
  delta = np.array([ s*eps, sib ])/(s+b)
  epsV = np.array([ eps, 0 ])
  N = theo_n(model, hypo)
  dnds = dNds(model, hypo)
  dth = theo_dth(model, data, hypo)
  return n*(dnds/N)**2 + np.dot((1 - n/N)*epsV + n/N**2*dnds*(s+b)*delta, dth)

# Theory reference for the Hessian of the NLL (d^2lambda/ds^2), approximate version
def theo_hess_approx(model, data, hypo) :
  s,b,eps,sib = model_inputs(model, hypo)
  n, ae, ab = data_inputs(data)
  N = theo_n(model, hypo)
  dnds = dNds(model, hypo)
  sys2 = s**2*eps**2 + sib**2
  return (n*(s+b)**2*dnds**2 - eps**2*N*(N - n)*s*(s+b) - n*dnds*sys2*(n*dnds - (s+b)))/(N**2*((s+b)**2 + n*sys2))

# Theory reference for the Hessian components
def theo_hess_12345(model, data, hypo) :
  s,b,eps,sib = model_inputs(model, hypo)
  n, ae, ab = data_inputs(data)
  N = theo_n(model, hypo)
  dnds = dNds(model, hypo)
  deltaN = np.array([ s*eps, sib ])
  epsV = np.array([ eps, 0 ])
  dth = theo_dth(model, data, hypo)
  p3 = +n*(dnds/N)**2
  p4 = +np.dot(epsV, dth)*(1 - n/N)
  p5 = +np.dot(deltaN, dth)*dnds*n/N**2
  return 0,0,p3,p4,p5

reals = model.reals()
real_vals = model.real_vals(hypo)
prof = Profiler(data)
self = prof

n_noms = model.n_exp(hypo)
n_tots = n_noms.sum(axis=0)
print_results('Total yields', n_tots[0], theo_n(model, hypo))

p,q = prof.pq_einsum(hypo)
p_th,q_th = theo_pq(model, data, hypo)
print_results('P', p, p_th)
print_results('Q', q, q_th)

print_results('Profiled NPs', prof.profile(hypo).np_values, theo_th(model, data, hypo), theo_th_alt(model, data, hypo))

theta_hat = self.profile(hypo).np_values
impacts = model.impacts

grad_poi_p = self.grad_poi(hypo, reals, real_vals, 'p')  # shape = (n_bins, n_pois)
grad_poi_g = self.grad_poi(hypo, reals, real_vals, 'g')  # shape = (n_bins, n_pois)
print_results('dN/ds', grad_poi_p[0][0], dNds(model, hypo))
print_results('Gradient', prof.gradient(model.ref_pars)[0], theo_grad(model, data, hypo))

hess_poi_np_p = self.hess_poi_np(reals, real_vals, 'p')  # shape = (n_bins, n_nps, n_pois)
hess_poi_np_g = self.hess_poi_np(reals, real_vals, 'g')  # shape = (n_bins, n_nps, n_pois)
print_results('d^2N/dsdth', hess_poi_np_p[0][0][0], model.impacts[0][0][0])

n_noms_p = self.slice_bins(n_noms, 'p', 1)
n_noms_g = self.slice_bins(n_noms, 'g', 1)
n_tots_p = self.slice_bins(n_tots, 'p')
n_tots_g = self.slice_bins(n_tots, 'g')
rel_noms_p = np.divide(n_noms_p, n_tots_p[None,:], out=np.zeros_like(n_noms), where=n_tots_p[None,:]!=0)
delta_noms_p = np.einsum('ki,kip->ip', rel_noms_p, self.slice_bins(impacts, 'p', 1), optimize=self.optimize_einsum)
delta_n_noms_g = np.einsum('ki,kip->ip', n_noms_g, self.slice_bins(impacts, 'g', 1), optimize=self.optimize_einsum)
dth = self.theta_hat_grad(theta_hat, grad_poi_p, hess_poi_np_p, grad_poi_g, hess_poi_np_g, delta_noms_p, delta_n_noms_g, impacts, n_noms_p, n_noms_g)
print_results('dth/ds', dth, theo_dth(model, data, hypo)[:,None], theo_dth_alt(model, data, hypo)[:,None])

dp,dq = prof.grad_pq_poisson(grad_poi_p, hess_poi_np_p, delta_noms_p, n_noms_p, data.counts)
dp = dp[:,:,0]
dq = dq[:,0]
theo_dp, theo_dq = theo_dp_dq(model, data, hypo)
print_results('dP/ds', dp, theo_dp)
print_results('dQ/ds', dq, theo_dq)

counts_p = self.slice_bins(self.data.counts, 'p')
rel_grad_p = self.rel_qty(grad_poi_p, n_tots_p)  # shape = (n_bins, n_pois)
hess_pois_p = self.hess_pois(hypo, reals, real_vals, 'p')  # shape = (n_bins, n_pois, n_pois)
print_results('d^2N/ds^2', hess_pois_p)

# Uncomment for even more details
rel_hess_pois_p  = self.rel_qty(hess_pois_p, n_tots_p)  # shape = (n_bins, n_pois, n_pois)
rel_hess_poi_np_p  = self.rel_qty(hess_poi_np_p, n_tots_p)  # shape = (n_bins, n_nps, n_pois)
hess_p1 = +hess_pois_p.sum(axis=0)
hess_p2 = -np.einsum('iab,i->ab', rel_hess_pois_p, counts_p, optimize=self.optimize_einsum)
hess_p3 = +np.einsum('ia,ib,i->ab', rel_grad_p, rel_grad_p, counts_p, optimize=self.optimize_einsum)
hess_p4 = +np.einsum('pa,ipb,i->ab', dth, rel_hess_poi_np_p, n_tots_p - counts_p, optimize=self.optimize_einsum)
hess_p5 = +np.einsum('pa,ib,ip,i->ab', dth, rel_grad_p, delta_noms_p, counts_p, optimize=self.optimize_einsum)
theo_p1, theo_p2, theo_p3, theo_p4, theo_p5 = theo_hess_12345(model, data, hypo)
print_results('hess_p1', hess_p1[0][0], theo_p1)
print_results('hess_p2', hess_p2[0][0], theo_p2)
print_results('hess_p3', hess_p3[0][0], theo_p3)
print_results('hess_p4', hess_p4[0][0], theo_p4)
print_results('hess_p5', hess_p5[0][0], theo_p5)

print_results('Hessian (ref)', prof.hessian(model.ref_pars)[0][0], theo_hess(model, data, hypo), theo_hess_approx(model, data, hypo))
print('A small mismatch in the second result (TAlt) is acceptable since it is known to be approximate only.')
