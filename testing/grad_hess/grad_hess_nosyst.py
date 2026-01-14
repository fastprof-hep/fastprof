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

# Define the model
model_name = 'examples/counting_sb.json'
model = Model.create(model_name)
data = Data(model).load(model_name)
#data.counts = np.array([ 7 ]) # Asimov is at 5, move away from it to get interesting NP pulls


# Utility function to extract model parameters
def model_inputs(model, hypo) :
  s_nom = model.nominal_yields[0][0] # signal, bin 0
  b_nom = model.nominal_yields[1][0] # bkg, bin 0
  s = s_nom*hypo['nsig']
  b = b_nom*model.channels['SR'].samples['Background'].norm.val
  return s,b

# Utility function to extract data parameters
def data_inputs(datao) :
  n = data.counts[0]
  return n

# Theory reference for n_tot (expected bin yields)
def theo_ns(model, hypo) :
  s,b = model_inputs(model, hypo)
  return np.array([ s, b ])

# Theory reference for n_tot (total expected bin yield)
def theo_n(model, hypo) :
  return theo_ns(model,hypo).sum()

# Theory reference for the gradient of the NLL (dlambda/ds)
def theo_grad(model, data, hypo) :
  s,b = model_inputs(model, hypo)
  n = data_inputs(data)
  N = theo_n(model, hypo)
  return 2*(1 - n/N)

# Theory reference for the dP, dQ components of dth
def theo_hess(model, data, hypo) :
  s,b = model_inputs(model, hypo)
  n = data_inputs(data)
  N = theo_n(model, hypo)
  return n*(1/N)**2

# Theory reference for the Hessian components
def theo_hess_12345(model, data, hypo) :
  s,b = model_inputs(model, hypo)
  n = data_inputs(data)
  N = theo_n(model, hypo)
  p3 = n*(1/N)**2
  return 0,0,p3,0,0

hypo = model.ref_pars
reals = model.reals()
real_vals = model.real_vals(hypo)
prof = Profiler(data)
self = prof

n_noms = model.n_exp(hypo)
n_tots = n_noms.sum(axis=0)
print_results('Total yields', n_tots[0], theo_n(model, hypo))

grad_poi_p = self.grad_poi(hypo, reals, real_vals, 'p')  # shape = (n_bins, n_pois)
grad_poi_g = self.grad_poi(hypo, reals, real_vals, 'g')  # shape = (n_bins, n_pois)
print_results('dN/ds', grad_poi_p[0][0], 1)
print_results('Gradient', prof.gradient(model.ref_pars)[0], theo_grad(model, data, hypo))

n_noms_p = self.slice_bins(n_noms, 'p', 1)
n_noms_g = self.slice_bins(n_noms, 'g', 1)
n_tots_p = self.slice_bins(n_tots, 'p')
n_tots_g = self.slice_bins(n_tots, 'g')
rel_noms_p = np.divide(n_noms_p, n_tots_p[None,:], out=np.zeros_like(n_noms), where=n_tots_p[None,:]!=0)

counts_p = self.slice_bins(self.data.counts, 'p')
rel_grad_p = self.rel_qty(grad_poi_p, n_tots_p)  # shape = (n_bins, n_pois)
hess_pois_p = self.hess_pois(hypo, reals, real_vals, 'p')  # shape = (n_bins, n_pois, n_pois)
print_results('d^2N/ds^2', hess_pois_p)

rel_hess_pois_p  = self.rel_qty(hess_pois_p, n_tots_p)  # shape = (n_bins, n_pois, n_pois)
hess_p1 = hess_pois_p.sum(axis=0)
hess_p2 = np.einsum('iab,i->ab', rel_hess_pois_p, counts_p, optimize=self.optimize_einsum)
hess_p3 = np.einsum('ia,ib,i->ab', rel_grad_p, rel_grad_p, counts_p, optimize=self.optimize_einsum)
hess_p4 = [[0]]
hess_p5 = [[0]]
theo_p1, theo_p2, theo_p3, theo_p4, theo_p5 = theo_hess_12345(model, data, hypo)
print_results('hess_p1', hess_p1[0][0], theo_p1)
print_results('hess_p2', hess_p2[0][0], theo_p2)
print_results('hess_p3', hess_p3[0][0], theo_p3)
print_results('hess_p4', hess_p4[0][0], theo_p4)
print_results('hess_p5', hess_p5[0][0], theo_p5)
print_results('Hessian (ref)', prof.hessian(model.ref_pars)[0][0], theo_hess(model, data, hypo))
