"""Module containing the algorithms for negative log-likelihood (NLL) minimization of NPs

  The minimization is performed with respect to *nuisance parameters* (NPs).
  fastprof models are by definition linear in the NPs, and minimization wrt
  the NPs is therefore a linear problem.

  Minimizing wrt NPs for a given set of POI values is called "profiling",
  and the :class:`Profiler` class performs the linear minimization.

  Profiling over NPs allows to define the profile likelihood (PL) of a given
  likelihood model, where all the NPs are profiled over and only the POIs remain
  as parameters of the PL.
"""

import numpy as np
import scipy.linalg
from .params import Parameters
from .likelihood import Likelihood, POI
from .core import Model, Data
from .model_tools import pretty_dict

# -------------------------------------------------------------------------
class Profiler :
  """Minimizer algorithm for NPs

  The class implements NLL minimization for linear parameters, following
  the algorithm described in the package documentation.

  The main inputs to the computation are stored in the likelihood model
  (class :class:`.core.Model`). The algorithm performs the minimally
  required computations of the quantities that depend on the provided dataset
  and POI values.

  Attributes:
     data (Data)           : the dataset used to compute the NLL
     min_pars (Parameters) : best-fit parameter values (stored by the
                             minimization routine)
     min_deltas (np.ndarray) : difference between the best-fit NP values
        and the hypothesis NP values used as reference point (stored by the
        minimization routine).
  """


  optimize_einsum = True


  def __init__(self, data : Data, verbosity : int = 0) :
    """Initialize the Profiler object

      Args:
         data     : the dataset used for the NLL computation
    """
    self.data = data
    self.verbosity = verbosity
    self.min_pars = None
    self.min_deltas = None


  def profile(self, hypo : Parameters) -> Parameters :
    """Compute the best-fit NP values for a given POI hypothesis

      The hypothesis provided as input can be a :class:`Parameters`
      object, or any input that can be used to build one (see
      :meth:`Parameters.__init__`).
      If only POIs are provided, the NPs will initially be set
      to the aux. obs. values in the dataset.

      The return value is a copy of the input object with NP
      set to their profile values (best-fit values of the NP for
      the given POI values)

      Args:
         hypo : the POI hypothesis at which to perform the minimization
      Returns:
         the profiled values
    """
    self.p, self.q = self.pq_einsum(hypo)
    if self.verbosity > 3 :
      print('== Profiler: profiling using')
      print('P = \n', self.p)
      print('Q = \n', self.q)
    d = np.linalg.det(self.p)
    if abs(d) < (1E-3)**self.q.size :
      print('== Linear system has an ill-conditioned coefficient matrix (det=%g), returning null result' % d)
      print('Profiling at hypothesis', hypo)
      print('P = \n', self.p)
      deltas = np.zeros(self.data.model.nnps)
    else :
      # all of the lines below should give the same results
      deltas = scipy.linalg.solve(self.p, self.q, assume_a='sym')
      # deltas = scipy.sparse.linalg.cg(self.p, self.q)[0]
      # deltas = np.linalg.inv(self.p).dot(self.q)
    nps = hypo.np_values + deltas
    self.min_deltas = Parameters(hypo.poi_values, deltas, self.data.model.pois, self.data.model.nps)
    self.min_pars   = Parameters(hypo.poi_values, nps   , self.data.model.pois, self.data.model.nps)
    if self.verbosity > 0 and np.any(np.absolute(deltas) > 5) and hypo.nps is not None :
      print('WARNING: large pulls found during profiling at hypothesis')
      print(pretty_dict(hypo.dict(pois_only=True), prefix='   '))
      print('  Pulls:')
      print(pretty_dict({ par.name : f'{pull:+8.5g} (unscaled: {par.unscaled_value(val):+8g}, nominal: {par.nominal_value:+8g})' for par, pull, val in zip(hypo.nps.values(), deltas, nps) if abs(val) > 5 }, prefix='   '))
    if self.verbosity > 2 :
      print('== Profiler: for hypo :')
      print(hypo)
      print('obtained deltas = ', deltas)
      print('profiled nps = ', nps)
    return self.min_pars


  def profile_nll(self, hypo : Parameters) -> float :
    """Compute the best-fit NLL for a given POI hypothesis

      Same as :meth:`Profiler.profile` above, but returns the
      best-fit NLL value instead of the best-fit parameters. The
      best-fit parameters can still be accessed through the
      `min_pars` attribute
      Args:
         hypo  : the POI hypothesis at which to perform the minimization
      Returns:
         The best-fit NLL value
    """
    self.profile(hypo)
    return self.data.model.nll(self.min_pars, self.data)


  def gradient(self, hypo : Parameters, exact : bool = False) -> np.ndarray :
    """Return the derivatives of the negative log-likelihood wrt the POIs

      Note that this is the gradient of the NLL, not 2*NLL.
      Output format: 1D np.ndarray of size `npois`.

      Args:
         hypo : parameter values at which to compute the likelihood
         data : observed dataset for which to compute the likelihood
      Returns:
         Values of the derivatives of the negative log-likelihood wrt the POIs.
    """

    # The derivative of the NLL is a sum of Poisson and Gaussian terms
    # For Poisson , dNLL/dmu_a = sum_i (G^(a)_i - n_i g^(a)_i)
    # For Gaussian, dNLL/dmu_a = sum_i (G^(a)_ij H_ij (N_i - n_i)
    # where i,j run over bins of the appropriate type
    # N_i the nexp and n_i the observed counts and G^(a)_i is the derivative of N_i wrt POI a.
    model = self.data.model
    reals = model.reals()
    real_vals = model.real_vals(hypo)
    n_noms = model.n_exp(hypo) # shape = (n_samples, n_bins)
    n_tots = n_noms.sum(axis=0)  # shape = (n_bins)
    grad_p = None
    grad_g = None
    corr = self.grad_corr(hypo) if exact else None
    if model.nbins_poisson > 0 :
      # The code below computes N_tot, to be used in the factor (1 - n_obs/N_tot) that enters the gradient.
      # This should be just computed as N_tot = (n_nom*k_exp).sum(axis=0), i.e. using the code below:
      # n_tots_p = self.slice_bins(n_tots, 'p')
      # However it turns out that this is not exactly matching the definition in the profiling: here for the
      # Poisson case, we linearize n_obs/N_tot ~ n_obs/sum_over_samples[n_nom/(1/k)] so that the expression is linear in k
      # The code below reproduces this, which makes it somewhat more numerically consistent.
      n_noms_p = self.slice_bins(model.n_nom(hypo), 'p', axis=1) # shape = (n_samples, n_bins)
      inv_k_exp = self.slice_bins(model.cut_k_exp(hypo, scale=-1), 'p', axis=1) # shape = (n_samples, n_bins)
      n_tots_p = np.divide(n_noms_p, inv_k_exp).sum(axis=0)
      # The rest below is independent of this change.
      counts_p = self.slice_bins(self.data.counts, 'p')
      grad_poi_p = self.grad_poi(hypo, reals, real_vals, 'p')  # shape = (n_bins, n_pois)
      rel_grads_p = self.rel_qty(grad_poi_p, n_tots_p) # shape = (n_bins, n_pois)
      grad_p = grad_poi_p.sum(axis=0) - np.einsum('ia,i->a', rel_grads_p, counts_p)
      # if exact : print('njpb corr', corr)
      if self.verbosity > 2 :
        print('== Profiler: computing Poisson gradient for hypo :')
        print(hypo)
        print('obtained gradient = ', grad_p)
    if model.nbins_gaussian > 0 :
      n_noms = model.n_exp(hypo) # shape = (n_samples, n_bins)
      n_tots = n_noms.sum(axis=0)  # shape = (n_bins)
      n_tots_g = self.slice_bins(n_tots, 'g')
      counts_g = self.slice_bins(self.data.counts, 'g')
      grad_poi_g = self.grad_poi(hypo, reals, real_vals, 'g')  # shape = (n_bins, n_pois)
      grad_g = np.einsum('ia,ij,j->a', grad_poi_g, model.poi_hessian, n_tots_g - counts_g)
      if self.verbosity > 2 :
        print('== Profiler: computing Gaussian gradient for hypo :')
        print(hypo)
        print('obtained gradient = ', grad_g)
      if grad_p is None : return grad_g + corr if exact else grad_g
    if grad_g is None : return grad_p + corr if exact else grad_p
    return grad_p + grad_g + corr if exact else grad_p + grad_g


  def grad_corr(self, hypo : Parameters) :
    # Below is the "small" (?) correction
    n_noms = model.n_exp(hypo) # shape = (n_samples, n_bins)
    n_tots = n_noms.sum(axis=0)  # shape = (n_bins)
    n_noms_p = self.slice_bins(n_noms, 'p', axis=1)
    n_noms_g = self.slice_bins(n_noms, 'g', axis=1)
    n_tots_p = self.slice_bins(n_tots, 'p')
    n_tots_g = self.slice_bins(n_tots, 'g')
    impacts_p = self.slice_bins(model.impacts, 'p', axis=1)
    counts_p = self.slice_bins(self.data.counts, 'p')
    grad_poi_p = self.grad_poi(hypo, reals, real_vals, 'p')  # shape = (n_bins, n_pois)
    grad_poi_g = self.grad_poi(hypo, reals, real_vals, 'g')  # shape = (n_bins, n_pois)
    hess_poi_np_p = self.hess_poi_np(reals, real_vals, 'p')  # shape = (n_bins, n_nps, n_pois)
    hess_poi_np_g = self.hess_poi_np(reals, real_vals, 'g')  # shape = (n_bins, n_nps, n_pois)
    rel_grads_p = self.rel_qty(grad_poi_p, n_tots_p) # shape = (n_bins, n_pois)
    dNdth = - model.constraint_hessian.dot(self.data.aux_obs - hypo.np_values) - self.pq_einsum_poisson(n_noms_p, counts_p, impacts_p)[1]
    rel_noms_p = np.divide(n_noms_p, n_tots_p[None,:], out=np.zeros_like(n_noms_p), where=n_tots_p[None,:]!=0)
    delta_noms_p = np.einsum('ki,kip->ip', rel_noms_p, self.slice_bins(impacts, 'p', axis=1), optimize=self.optimize_einsum)
    delta_n_noms_g = np.einsum('ki,kip->ip', n_noms_g, self.slice_bins(impacts, 'g', axis=1), optimize=self.optimize_einsum)
    dth = self.theta_hat_grad(hypo.np_values, grad_poi_p, hess_poi_np_p, grad_poi_g, hess_poi_np_g, delta_noms_p, delta_n_noms_g, impacts, n_noms_p, n_noms_g)
    return np.dot(dNdth, dth)


  def hessian_direct(self, hypo : Parameters) -> np.ndarray :
    """Return the Hessian matrix of the negative log-likelihood wrt the POIs

      Output format: 2D np.ndarray of size `npois` x `npois`.

      This is a direct computation at the profiled NP values, using the
      derivatives of the profiled NPs wrt the POIs.

      This is equivalent to the hessian function below, but more complicated and less easy
      to debug so left here only for reference. Swapping it in for hessian below should not
      change any results.

      Args:
         hypo : parameter values at which to compute the likelihood
      Returns:
         Hessian matrix of the negative log-likelihood wrt the POIs.
    """
    # The derivative of the NLL is a sum of Poisson and Gaussian terms
    # For Poisson , dNLL/(dmu_a dmu_b) = sum_i ( H^(a,b)_i - n_i*( H^(a,b)_i - G^(a)_i*G^(b)_i ))
    # For Gaussian, dNLL/(dmu_a dmu_b) = sum_i ( H^(a,b)_i H_ij (N_j - n_j) + G^(a)_i H_ij G^(b)_j ))
    # Where N_i the nexp and n_i the observed counts, H_ij is the inverse comvariance of Gaussian bins,
    # G^(a)_i is the derivative of N_i wrt POI a and H^(a,b)_i its the derivative wrt POIS a and b.
    model = self.data.model
    reals = model.reals()
    real_vals = model.real_vals(hypo)
    n_noms = model.n_exp(hypo) # shape = (n_samples, n_bins)
    n_tots = n_noms.sum(axis=0)  # shape = (n_bins)
    theta_hat = self.profile(hypo).np_values
    impacts = model.impacts
    hess_p = None
    hess_g = None
    grad_poi_p = self.grad_poi(hypo, reals, real_vals, 'p')  # shape = (n_bins, n_pois)
    grad_poi_g = self.grad_poi(hypo, reals, real_vals, 'g')  # shape = (n_bins, n_pois)
    hess_poi_np_p = self.hess_poi_np(reals, real_vals, 'p')  # shape = (n_bins, n_nps, n_pois)
    hess_poi_np_g = self.hess_poi_np(reals, real_vals, 'g')  # shape = (n_bins, n_nps, n_pois)
    n_noms_p = self.slice_bins(n_noms, 'p', axis=1)
    n_noms_g = self.slice_bins(n_noms, 'g', axis=1)
    n_tots_p = self.slice_bins(n_tots, 'p')
    n_tots_g = self.slice_bins(n_tots, 'g')
    rel_noms_p = np.divide(n_noms_p, n_tots_p[None,:], out=np.zeros_like(n_noms_p), where=n_tots_p[None,:]!=0)
    delta_noms_p = np.einsum('ki,kip->ip', rel_noms_p, self.slice_bins(impacts, 'p', axis=1), optimize=self.optimize_einsum)
    delta_n_noms_g = np.einsum('ki,kip->ip', n_noms_g, self.slice_bins(impacts, 'g', axis=1), optimize=self.optimize_einsum)
    dth = self.theta_hat_grad(theta_hat, grad_poi_p, hess_poi_np_p, grad_poi_g, hess_poi_np_g, delta_noms_p, delta_n_noms_g, impacts, n_noms_p, n_noms_g)
    if model.nbins_poisson > 0 :
      counts_p = self.slice_bins(self.data.counts, 'p')
      rel_grad_p = self.rel_qty(grad_poi_p, n_tots_p)  # shape = (n_bins, n_pois)
      hess_pois_p = self.hess_pois(hypo, reals, real_vals, 'p')  # shape = (n_bins, n_pois, n_pois)
      rel_hess_pois_p  = self.rel_qty(hess_pois_p, n_tots_p)  # shape = (n_bins, n_pois, n_pois)
      rel_hess_poi_np_p  = self.rel_qty(hess_poi_np_p, n_tots_p)  # shape = (n_bins, n_nps, n_pois)
      hess_p  = hess_pois_p.sum(axis=0)
      hess_p -= np.einsum('iab,i->ab', rel_hess_pois_p, counts_p, optimize=self.optimize_einsum)
      hess_p += np.einsum('ia,ib,i->ab', rel_grad_p, rel_grad_p, counts_p, optimize=self.optimize_einsum)
      hess_p += np.einsum('pa,ipb,i->ab', dth, rel_hess_poi_np_p, n_tots_p - counts_p, optimize=self.optimize_einsum)
      hess_p += np.einsum('pa,ib,ip,i->ab', dth, rel_grad_p, delta_noms_p, counts_p, optimize=self.optimize_einsum)
    if model.nbins_gaussian > 0 :
      counts_g = self.slice_bins(self.data.counts, 'g')
      impacts_g = self.slice_bins(impacts, 'g', axis=1)
      hess_pois_g = self.hess_pois(hypo, reals, real_vals, 'g')  # shape = (n_bins, n_pois, n_pois)
      hess_g  = np.einsum('iab,ij,j->ab', hess_pois_g, model.poi_hessian, n_tots_g - counts_g, optimize=self.optimize_einsum)
      hess_g += np.einsum('ia,ij,jb->ab', grad_poi_g, model.poi_hessian, grad_poi_g, optimize=self.optimize_einsum)
      hess_g += np.einsum('pa,ibp,ij,j->ab', dth, hess_poi_np_g, model.poi_hessian, n_tots_p - counts_p, optimize=self.optimize_einsum)
      hess_g += np.einsum('pa,ib,ij,jp->ab', dth, grad_poi_g, model.poi_hessian, delta_n_noms_g, optimize=self.optimize_einsum)
      if hess_p is None : return hess_g
    if hess_g is None : return hess_p
    return hess_p + hess_g


  def hessian(self, hypo : Parameters) -> np.ndarray :
    """Return the Hessian matrix of the negative log-likelihood wrt the POIs

      Output format: 2D np.ndarray of size `npois` x `npois`.

      This is a computation using the full Hessian in POIs and NPs

      Args:
         hypo : parameter values at which to compute the likelihood
      Returns:
         Hessian matrix of the negative log-likelihood wrt the POIs.
    """
    full_hess = self.full_hessian(hypo)
    try :
      full_corr = np.linalg.inv(full_hess)
      hess = np.linalg.inv(full_corr[:self.data.model.npois,:self.data.model.npois])
    except np.linalg.LinAlgError :
      full_corr = np.linalg.pinv(full_hess)
      hess = np.linalg.pinv(full_corr[:self.data.model.npois,:self.data.model.npois])
    return hess

  def full_hessian(self, min_pars) -> np.ndarray :
    """Return the full Hessian matrix of the negative log-likelihood wrt the POIs and NPs

      Output format: 2D np.ndarray of size (`npois` + `nnps`) x (`npois` + `nnps`).

      This puts together 4 blocks for the POI-POI, POI-NP,NP-POI and NP-NP
      Hessians.

      Args:
         hypo : parameter values at which to compute the likelihood
      Returns:
         Hessian matrix of the negative log-likelihood wrt the POIs and NPs
    """
    hess_pp = self.poi_poi_hessian(min_pars)
    hess_nn = self.np_np_hessian(min_pars)
    hess_pn = self.poi_np_hessian(min_pars)
    return np.block([[hess_pp, hess_pn],[hess_pn.T, hess_nn]])


  def poi_poi_hessian(self, hypo : Parameters) -> np.ndarray :
    """Return the Hessian matrix of the negative log-likelihood wrt the POIs

      Output format: 2D np.ndarray of size `npois` x `npois`.

      This is just the second derivative of the log-likelihood wrt the POIs,
      ignoring the NPs. It therefore does not require the derivatives of the profiled
      values wrt the POIs. However to get the full uncertainty on the POIs one needs
      to complement this with POI-NP and NP-NP blocks to get the full Hessian (see above)

      Args:
         hypo : parameter values at which to compute the likelihood
      Returns:
         Hessian matrix of the negative log-likelihood wrt the POIs.
    """
    # The derivative of the NLL is a sum of Poisson and Gaussian terms
    # For Poisson , dNLL/(dmu_a dmu_b) = sum_i ( H^(a,b)_i - n_i*( H^(a,b)_i - G^(a)_i*G^(b)_i ))
    # For Gaussian, dNLL/(dmu_a dmu_b) = sum_i ( H^(a,b)_i H_ij (N_j - n_j) + G^(a)_i H_ij G^(b)_j ))
    # Where N_i the nexp and n_i the observed counts, H_ij is the inverse comvariance of Gaussian bins,
    # G^(a)_i is the derivative of N_i wrt POI a and H^(a,b)_i its the derivative wrt POIS a and b.
    model = self.data.model
    reals = model.reals()
    real_vals = model.real_vals(hypo)
    n_noms = model.n_exp(hypo) # shape = (n_samples, n_bins)
    n_tots = n_noms.sum(axis=0)  # shape = (n_bins)
    hess_p = None
    hess_g = None
    grad_poi_p = self.grad_poi(hypo, reals, real_vals, 'p')  # shape = (n_bins, n_pois)
    grad_poi_g = self.grad_poi(hypo, reals, real_vals, 'g')  # shape = (n_bins, n_pois)
    n_tots_p = self.slice_bins(n_tots, 'p')
    n_tots_g = self.slice_bins(n_tots, 'g')
    if model.nbins_poisson > 0 :
      counts_p = self.slice_bins(self.data.counts, 'p')
      rel_grad_p = self.rel_qty(grad_poi_p, n_tots_p)  # shape = (n_bins, n_pois)
      hess_pois_p = self.hess_pois(hypo, reals, real_vals, 'p')  # shape = (n_bins, n_pois, n_pois)
      rel_hess_pois_p  = self.rel_qty(hess_pois_p, n_tots_p)  # shape = (n_bins, n_pois, n_pois)
      hess_p  = hess_pois_p.sum(axis=0)
      hess_p -= np.einsum('iab,i->ab', rel_hess_pois_p, counts_p, optimize=self.optimize_einsum)
      hess_p += np.einsum('ia,ib,i->ab', rel_grad_p, rel_grad_p, counts_p, optimize=self.optimize_einsum)
    if model.nbins_gaussian > 0 :
      counts_g = self.slice_bins(self.data.counts, 'g')
      hess_pois_g = self.hess_pois(hypo, reals, real_vals, 'g')  # shape = (n_bins, n_pois, n_pois)
      hess_g  = np.einsum('iab,ij,j->ab', hess_pois_g, model.poi_hessian, n_tots_g - counts_g, optimize=self.optimize_einsum)
      hess_g += np.einsum('ia,ij,jb->ab', grad_poi_g, model.poi_hessian, grad_poi_g, optimize=self.optimize_einsum)
      if hess_p is None : return hess_g
    if hess_g is None : return hess_p
    return hess_p + hess_g


  def np_np_hessian(self, hypo : Parameters) -> np.ndarray :
    """Return the Hessian matrix of the negative log-likelihood wrt the NPs

      Output format: 2D np.ndarray of size `nnps` x `nnps`.

      Args:
         hypo : parameter values at which to compute the likelihood
      Returns:
         Hessian matrix of the negative log-likelihood wrt the NPs.
    """
    p, q = self.pq_einsum(hypo)
    return p # This is actually P+Γ, see documentation of pq_einsum


  def poi_np_hessian(self, hypo : Parameters) -> np.ndarray :
    """Return the off-diagonal POI-NP block of the Hessian matrix of the negative log-likelihood

      Output format: 2D np.ndarray of size `npois` x `nnps`.

      Args:
         hypo : parameter values at which to compute the likelihood
      Returns:
         POI-NP block of the Hessian matrix of the negative log-likelihood
    """
    model = self.data.model
    reals = model.reals()
    real_vals = model.real_vals(hypo)
    n_noms = model.n_exp(hypo) # shape = (n_samples, n_bins)
    n_tots = n_noms.sum(axis=0)  # shape = (n_bins)
    impacts = model.impacts
    grad_poi_p = self.grad_poi(hypo, reals, real_vals, 'p')  # shape = (n_bins, n_pois)
    grad_poi_g = self.grad_poi(hypo, reals, real_vals, 'g')  # shape = (n_bins, n_pois)
    hess_poi_np_p = self.hess_poi_np(reals, real_vals, 'p')  # shape = (n_bins, n_nps, n_pois)
    hess_poi_np_g = self.hess_poi_np(reals, real_vals, 'g')  # shape = (n_bins, n_nps, n_pois)
    n_noms_p = self.slice_bins(n_noms, 'p', axis=1)
    n_noms_g = self.slice_bins(n_noms, 'g', axis=1)
    n_tots_p = self.slice_bins(n_tots, 'p')
    n_tots_g = self.slice_bins(n_tots, 'g')
    rel_noms_p = np.divide(n_noms_p, n_tots_p[None,:], out=np.zeros_like(n_noms_p), where=n_tots_p[None,:]!=0)
    delta_noms_p = np.einsum('ki,kip->ip', rel_noms_p, self.slice_bins(impacts, 'p', axis=1), optimize=self.optimize_einsum)
    delta_n_noms_g = np.einsum('ki,kip->ip', n_noms_g, self.slice_bins(impacts, 'g', axis=1), optimize=self.optimize_einsum)
    dp, dq = self.grad_pq(grad_poi_p, hess_poi_np_p, delta_noms_p, n_noms_p,
                          grad_poi_g, hess_poi_np_g, delta_n_noms_g, impacts)
    return -dq.T


  def slice_bins(self, qty : np.ndarray, channel_type, axis = 0) :
    """Non-public helper function to slice an array to only the Poisson or Gaussian bins


      Args:
         qty : the array to work on
         channel_type : 'g' for Gaussian channels, 'p' (or anything else) for Poisson channels.
         axis : the axis to work on
      Returns:
         The truncated version of the array
    """
    if channel_type == 'g' :
      return qty.take(indices=range(self.data.model.nbins_poisson, self.data.model.nbins), axis=axis)
    return qty.take(indices=range(0, self.data.model.nbins_poisson), axis=axis)


  def rel_qty(self, abs_qty : np.ndarray, n_tots : np.ndarray, channel_type = 'a') -> np.ndarray :
    """Non-public helper function to compute the relative version of a quantity (Q/N)

      Output format: np.ndarray of same shape as the abs_qty, equal to abs_qty/n_tots.
      In bins where n_tots is zero, rel_qty is set to 0 as well.
      To make the division work, n_tots is extended by the necessary number of dimension (extra_dim).

      Args:
         abs_qty : the absolute quantity
         n_tots : the total expected bin yields (np.ndarray with shape `n_bins`, summed over samples)
      Returns:
         The relative quantity abs_qty/n_tots
    """
    extra_dim = abs_qty.ndim - 1
    return np.divide(abs_qty, n_tots[(...,) + (None,)*extra_dim], out=np.zeros_like(abs_qty), where=n_tots[(...,) + (None,)*extra_dim]!=0)


  def pq_einsum(self, hypo : Parameters) -> (np.ndarray, np.ndarray) :
    """Non-public helper function to compute inputs to the minimization

      Computes the matrix P and the vector Q that enter into the
      lienar equation providing the best-fit NP balues

      Args:
         hypo : the POI hypothesis at which to perform the minimization
      Returns:
         the pair (P + Γ, Q + Γ.daux)
    """
    model = self.data.model
    n_noms = model.n_exp(hypo)
    # i : bin index
    # k,l : sample indices
    # a,b,c : NP indices
    (p, q) = (None, None)
    if model.nbins_poisson > 0 :
      (p, q) = self.pq_einsum_poisson(self.slice_bins(n_noms, 'p', 1), self.slice_bins(self.data.counts, 'p'), self.slice_bins(model.impacts, 'p', 1))
    if model.nbins_gaussian > 0 :
      (p_g, q_g) = self.pq_einsum_gaussian(self.slice_bins(n_noms, 'g', 1), self.slice_bins(self.data.counts, 'g'), self.slice_bins(model.impacts, 'g', 1))
      if p is None :
        (p, q) = (p_g, q_g)
      else :
        (p, q) = (p + p_g, q + q_g)
    p_gam = p + model.constraint_hessian
    q_gam = q + model.constraint_hessian.dot(self.data.aux_obs - hypo.np_values)
    if self.verbosity > 4 :
      print('== Profiler: using profile matrices')
      print('P   = \n', p)
      print('G   = \n', model.constraint_hessian)
      print('Q   = \n', q)
      print('G.a = \n', model.constraint_hessian.dot(self.data.aux_obs - hypo.np_values))
    return (p_gam,q_gam)


  def pq_einsum_poisson(self, n_noms : np.ndarray, counts : np.ndarray, impacts : np.ndarray) -> (np.ndarray, np.ndarray) :
    """Non-public helper function to compute minimization inputs for Poisson channels

      The P and Q matrices (see previous method) take separate contributions from
      channels with Poisson and Gaussian distributions. This function
      computes the Poisson contributions.

      The `counts` and `impacts` arguments are passed so that they can be computed
      only once and then used twice for the Poisson and Gaussian contributions

      Args:
         n_noms : array of nominal event yields, with shape `n_samples x n_bins`
         counts : array of observed event yields, with shape `n_bins`
         impacts : array of NP impact values, with shape `n_samples x n_bins x n_nps`
      Returns:
         the pair (P, Q) for Poisson channels
    """
    # i : bin index
    # k,l : sample indices
    # p,q : NP indices
    n_tots = n_noms.sum(axis=0)
    # We need to transpose since n_noms has dimension `n_samples x n_bins`, so an extra dimension
    # compared to n_tots that comes *before* the n_bins dimension. rel_qty can deal with extra dimensions
    # *after* the n_bins one, so this works after transpose (which we revert afterwards)
    rel_noms = self.rel_qty(n_noms.T, n_tots).T
    delta_noms = np.einsum('ki,kip->ip', rel_noms, impacts, optimize=self.optimize_einsum)
    if self.verbosity > 5 :
      print('== Profiler: using Poisson profile matrices')
      print('n_tots = \n', n_tots)
      print('rel_noms = \n', rel_noms)
      print('delta_nom = \n', delta_noms)
    p = np.einsum('i,ip,iq->pq', counts, delta_noms, delta_noms, optimize=self.optimize_einsum)
    q = np.einsum('i,ip->p', counts - n_tots, delta_noms, optimize=self.optimize_einsum)
    return (p,q)


  def pq_einsum_gaussian(self, n_noms : np.ndarray, counts : np.ndarray, impacts : np.ndarray) -> (np.ndarray, np.ndarray) :
    """Non-public helper function to compute minimization inputs for Gaussian channels

      The P and Q matrices (see previous method) take separate contributions from
      channels with Poisson and Gaussian distributions. This function
      computes the Gaussian contributions.

      The `counts` and `impacts` arguments are passed so that they can be computed
      only once and then used twice for the Poisson and Gaussian contributions

      Args:
         n_noms : array of nominal event yields, with shape `n_samples x n_bins`
         counts : array of observed event yields, with shape `n_bins`
         impacts : array of NP impact values, with shape `n_samples x n_bins x n_nps`
      Returns:
         the pair (P, Q) for Gaussian channels
    """
    # i,j : bin indices
    # k,l : sample indices
    # a,b,c : NP indices
    n_tots = n_noms.sum(axis=0)
    hessian = self.data.model.poi_hessian
    delta_nom = np.einsum('ki,kip->ip', n_noms, impacts, optimize=self.optimize_einsum)
    p = np.einsum('ip,ij,jq->pq', delta_nom, hessian, delta_nom, optimize=self.optimize_einsum)
    q = np.einsum('ip,ij,j->p'  , delta_nom, hessian, counts - n_tots, optimize=self.optimize_einsum)
    return (p,q)


  def grad_poi(self, hypo : Parameters, reals : dict, real_vals : dict, channel_type) -> np.ndarray :
    """Non-public helper function to compute the derivatives of event yields wrt POIs

      Output format: 2D np.ndarray of shape `n_bins x n_pois` where `n_bins` is the
      number of Poisson or Gaussian bins (across all Poisson channels) and `n_pois` is the
      number of POIs.

      Args:
         hypo : parameter values at which to compute the likelihood
         reals : all real quantities in the model (POIs and Expressions) as {name : obj} dict
         real_values: all real values in the model (POIs and Expressions) as {name : value} dict
         channel_type : 'g' for Gaussian channels, 'p' (or anything else) for Poisson channels.
      Returns:
         Values of the derivatives of event yields wrt POIs
    """
    # k,l : sample indices
    # i, j : bin indices
    # p,q : NP indices
    # a,b : POI indices
    model = self.data.model
    # samples_tensor makes a tensor with dimensions (n_samples, n_bins, n_payload), and here n_payload is n_pois
    grad_nom = model.samples_tensor(lambda sample : sample.gradient(model.pois, reals, real_vals), (len(model.pois),), channel_type) # shape (n_samples, n_bins, n_pois)
    if grad_nom is None : return None # case of no channels of this type
    # cut_k_exp applies the NP modifications, by element-wise multiplication.
    k_exp = self.slice_bins(model.cut_k_exp(hypo), channel_type, axis=1) # shape = (n_samples, n_bins)
    return np.einsum('kia,ki->ia', grad_nom, k_exp)


  def hess_pois(self, hypo : Parameters, reals : dict, real_vals : dict, channel_type) -> np.ndarray :
    """Non-public helper function to compute the second derivatives of event yields wrt POIs

      Output format: 3D np.ndarray of shape `n_bins x n_pois x n_pois` where `n_bins` is the
      number of Poisson or Gaussian bins (across all Poisson channels) and `n_pois` is the
      number of POIs.

      Args:
         hypo : parameter values at which to compute the likelihood
         reals : all real quantities in the model (POIs and Expressions) as {name : obj} dict
         real_values: all real values in the model (POIs and Expressions) as {name : value} dict
         channel_type : 'g' for Gaussian channels, 'p' (or anything else) for Poisson channels.
      Returns:
         Values of the second derivatives of event yields wrt POIs
    """
    # k,l : sample indices
    # i, j : bin indices
    # p,q : NP indices
    # a,b : POI indices
    model = self.data.model
    # samples_tensor makes a tensor with dimensions (n_samples, n_bins, n_payload), and here n_payload is n_pois, n_pois
    hess_nom = model.samples_tensor(lambda sample : sample.hessian(model.pois, reals, real_vals), (len(model.pois), len(model.pois)), channel_type) # shape (n_samples, n_bins, n_pois, n_pois)
    if hess_nom is None : return None # case of no channels of this type
    # cut_k_exp applies the NP modifications, by element-wise multiplication.
    k_exp = self.slice_bins(model.cut_k_exp(hypo), channel_type, axis=1) # shape = (n_samples, n_bins)
    return np.einsum('kiab,ki->iab', hess_nom, k_exp)


  def theta_hat_grad(self, theta_hat : np.ndarray, grads_p : np.ndarray, hess_poi_nps_p : np.ndarray, grads_g : np.ndarray, hess_poi_nps_g : np.ndarray,
                     delta_noms_p : np.ndarray, delta_n_noms_g : np.ndarray, impacts : np.ndarray, n_noms_p : np.ndarray, n_noms_g : np.ndarray) -> np.ndarray :
    """"Non-public helper function to compute the derivative of the best-fit NP values wrt POIs

      Output format: 2D np.ndarray of shape `n_nps x n_pois` where `n_nps` is the
      number of NPs and `n_pois` is the number of POIs.

      Args:
      Returns:
         Values of dtheta/dPOI (shape `n_nps x n_pois`)
    """
    (dp, dq) = self.grad_pq(grads_p, hess_poi_nps_p, delta_noms_p, n_noms_p,
                            grads_g, hess_poi_nps_g, delta_n_noms_g, impacts)
    dpth = np.einsum('pqa,q->pa', dp, theta_hat, optimize=self.optimize_einsum)  # shape (n_nps, n_pois)
    dth = scipy.linalg.solve(self.p, -dpth + dq, assume_a='sym')
    return dth


  def grad_pq(self, grads_p : np.ndarray, hess_poi_nps_p : np.ndarray, delta_noms_p : np.ndarray, n_noms_p : np.ndarray,
                    grads_g : np.ndarray, hess_poi_nps_g : np.ndarray, delta_n_noms_g : np.ndarray,
                    impacts : np.ndarray) -> (np.ndarray, np.ndarray) :
    (dp, dq) = (None, None)
    if self.data.model.nbins_poisson > 0 :
      counts_p = self.slice_bins(self.data.counts, 'p')
      (dp, dq) = self.grad_pq_poisson(grads_p, hess_poi_nps_p, delta_noms_p, n_noms_p, counts_p)
    if self.data.model.nbins_gaussian > 0 :
      counts_g = self.slice_bins(self.data.counts, 'g')
      impacts_g = self.slice_bins(impacts, 'g', 1)
      (dp_g, dq_g) = self.grad_pq_gaussian(grads_g, hess_poi_nps_g, impacts_g, delta_n_noms_g, counts_g)
      if dp is None :
        (dp, dq) = (dp_g, dq_g)
      else :
        (dp, dq) = (dp + dp_g, dq + dq_g)
    return (dp, dq)


  def grad_pq_poisson(self, grads : np.ndarray, hess_poi_nps : np.ndarray, delta_noms : np.ndarray, n_noms : np.ndarray, counts : np.ndarray) -> (np.ndarray, np.ndarray) :
    """Non-public helper function to compute dP/dmu and dQ/dmu for Poisson channel

      Args:
         n_noms : array of nominal event yields, with shape `n_samples x n_bins`
         counts : array of observed event yields, with shape `n_bins`
      Returns:
         the pair (P, Q) for Poisson channels
    """
    # k,l : sample indices
    # i, j : bin indices
    # p,q : NP indices
    # a,b : POI indices
    n_tots = n_noms.sum(axis=0)
    rel_grads = self.rel_qty(grads, n_tots)  # shape = (n_bins, n_pois)
    rel_hess_poi_nps = self.rel_qty(hess_poi_nps, n_tots)  # shape = (n_bins, n_nps, n_pois)
    delta_gs = rel_hess_poi_nps - np.einsum('ip,ia->ipa', delta_noms, rel_grads) # shape = (n_bins, n_nps, n_pois). note: no actual sum!
    dp  = np.einsum('i,ipa,iq->pqa', counts, delta_gs, delta_noms, optimize=self.optimize_einsum)
    dp += np.einsum('pqa->qpa', dp)
    dq  = np.einsum('i,ipa->pa', counts - n_tots, rel_hess_poi_nps, optimize=self.optimize_einsum)
    dq -= np.einsum('i,ia,ip->pa', counts, rel_grads, delta_noms, optimize=self.optimize_einsum)
    return (dp,dq)


  def grad_pq_gaussian(self, grads : np.ndarray, hess_poi_nps : np.ndarray, impacts : np.ndarray, delta_n_noms : np.ndarray, counts : np.ndarray) -> (np.ndarray, np.ndarray) :
    """Non-public helper function to compute minimization inputs for Gaussian channels

      The P and Q matrices (see previous method) take separate contributions from
      channels with Poisson and Gaussian distributions. This function
      computes the Gaussian contributions.

      The `obs` and `impacts` arguments are passed so that they can be computed
      only once and then used twice for the Poisson and Gaussian contributions

      Args:
         n_nom : array of nominal event yields, with shape `n_samples x n_bins`
         counts : array of observed event yields, with shape `n_bins`
         impacts : array of NP impact values, with shape `n_samples x n_bins x n_nps`
      Returns:
         the pair (P, Q) for Gaussian channels
    """
    # k,l : sample indices
    # i, j : bin indices
    # p,q : NP indices
    # a,b : POI indices
    hessian = self.data.model.poi_hessian
    dp = np.einsum('ipa,ij,jq->pqa', hess_poi_nps, hessian, delta_n_noms, optimize=self.optimize_einsum)
    dp += np.einsum('pqa->qpa', dp)
    dq = np.einsum('ia,ij,jp->pa', grads, hessian, delta_n_noms, optimize=self.optimize_einsum) \
       + np.einsum('i,ij,jpa->pa', grads, hessian, hess_poi_nps, optimize=self.optimize_einsum)
    return (dp,dq)


  def hess_poi_np(self, reals : dict, real_vals : dict, channel_type) -> np.ndarray :
    """Non-public helper function to compute the sum over samples for Delta*grad

      Output format: 3D np.ndarray of shape `n_bins x n_nps x n_pois` where `n_bins` is the
      number of Poisson or Gaussian bins (across all Poisson channels), n_nps is the number
      of NPs and `n_pois` is the number of POIs.

      Args:
         hypo : parameter values at which to compute the likelihood
         reals : all real quantities in the model (POIs and Expressions) as {name : obj} dict
         real_values: all real values in the model (POIs and Expressions) as {name : value} dict
         channel_type : 'g' for Gaussian channels, 'p' (or anything else) for Poisson channels.
      Returns:
         The sample sum of Delta*grad
    """
    # samples_tensor makes a tensor with dimensions (n_samples, n_bins, n_payload), and here n_payload is n_pois
    # cut_k_exp applies the NP modifications, by element-wise multiplication. To match the tensor dimensions, we
    # truncate it to Poisson bins and add one more dimension ('None')
    model = self.data.model
    grad_nom = model.samples_tensor(lambda sample : sample.gradient(model.pois, reals, real_vals), (len(model.pois),), channel_type)
    if grad_nom is None : return None # case of no channels of this type
    # Now we add the impacts tensor: this has dimensions `n_samples` x `n_bins` x `n_nps`
    deltas = self.slice_bins(model.impacts, channel_type, axis=1)
    return np.einsum('kia,kip->ipa', grad_nom, deltas)


# -------------------------------------------------------------------------
class ProfileLikelihood (Likelihood) :
  """Class representing the profile likelihood of a fastprof model

  Returns the profile likelihood after profiling away the NPs.

  Attributes:
    data  (Data)  : the dataset of the PL
    model (Model) : the statistical model of the PL
 """


  def __init__(self, data : Data, name : str = None) :
    """Initialize object attributes
      Args:
        data : the data (and model) of the fastprof model
        name : a name for the likelihood
    """
    super().__init__(data.model.name if name is None else name, data.model.pois, data.model.description, data.model.verbosity)
    self.data = data
    self.model = data.model
    self.prof = Profiler(self.data, verbosity=self.verbosity)
    self.pois = { poi.name : poi for poi in data.model.pois.values() }


  def profile_nps(self, poi_values : np.ndarray) -> Parameters :
    """Compute best-fit NP values for given POI values

      This method computes the best-fit NPs for given POI values
      ("profiling"). The heavy lifting is delegated to :class:`Profiler`.

      Args:
         pois : array of POI values
      Returns:
         the profile NLL value
    """
    hypo = Parameters(self.check_pois(self.poi_dict(poi_values), array_output=True), None, pois=self.model.pois, nps=self.model.nps)
    self.prof_nll = self.prof.profile_nll(hypo)
    return self.prof.min_pars


  def np_names(self) -> list :
    """Returns the list of NP names
      Returns:
        A list of NP name strings
    """
    return self.model.nps.keys()


  def eval_nps(self, poi_values : np.ndarray) -> dict :
    """Returns the central values of the NPs

      Args:
        poi_values  : array of POI values
      Returns:
        { par_name : par_value } dict containing NP values
    """
    self.profile_nps(poi_values)
    return { par.name : par.unscaled_value(self.prof.min_pars[par.name]) for par in self.model.nps.values() }


  def full_hessian(self, poi_values : np.ndarray) -> np.ndarray :
    """Returns the full (POIs+NPs) Hessian

      Returns:
        2D array of dimension (npois + nnps)^2
    """
    self.profile_nps(poi_values)
    full_hess = self.prof.full_hessian(self.prof.min_pars)
    # Rescale uncertainties to unscaled NPs (not pulls). But this is tricky:
    # aince we are dealing with the Hessian, which is 1/σ^2, we need to apply the
    # *inverse* scaling. So we use scaled_error to unscale the Hessian...
    for i, par in enumerate(self.model.nps.values()) :
      full_hess[self.model.npois + i, :] = par.scaled_error(full_hess[self.model.npois + i, :])
      full_hess[:, self.model.npois + i] = par.scaled_error(full_hess[:, self.model.npois + i])
    return full_hess


  def eval_nll(self, poi_values : np.ndarray) -> float :
    """Conpute the -log L value
      Args:
        poi_values : array of POI values
    """
    self.profile_nps(poi_values)
    if self.verbosity > 2 :
      print(f'== ProfileLikelihood: nll = {self.prof_nll} at par values')
      print(POI.dict_str(self.poi_dict(poi_values)))
    if self.verbosity > 3 : print(self.prof.min_pars)
    return self.prof_nll


  def gradient(self, poi_values : np.ndarray) -> np.ndarray :
    grad = self.prof.gradient(self.profile_nps(poi_values))
    if self.verbosity > 2 :
      print('== ProfileLikelihood: gradient = ')
      print(POI.dict_str(self.poi_dict(grad)))
      print('=- for POI values -----------------')
      print(POI.dict_str(poi_values))
    return grad


  def hessian(self, poi_values : np.ndarray) -> np.ndarray :
    return self.prof.hessian(self.profile_nps(poi_values))


  def generate(self, poi_values : dict) -> 'ProfileLikelihood' :
    # It is not completely clear what to do with the NPs here:
    # - Set them to 0 : this matches the "MC expectation" for this hypothesis
    # - Profile them: this matches the data, which is more in the spririt of profiling but can induce non-trivial effects
    # For simplicity, we stick to the first option for now. It is easy to change by using instead
    # hypo = self.profile_nps(poi_values)
    hypo = Parameters(self.check_pois(poi_values, array_output=True), None, pois=self.model.pois, nps=self.model.nps)
    data = self.model.generate_data(hypo)
    return ProfileLikelihood(data, self.model.name + '_toy')


  def asimov(self, poi_values : dict) :
    # It is not completely clear what to do with the NPs here:
    # - Set them to 0 : this matches the "MC expectation" for this hypothesis
    # - Profile them: this matches the data, which is more in the spririt of profiling but can induce non-trivial effects
    # For simplicity, we stick to the first option for now. It is easy to change by using instead
    # hypo = self.profile_nps(poi_values)
    hypo = Parameters(self.check_pois(poi_values, array_output=True), None, pois=self.model.pois, nps=self.model.nps)
    asimov_data = self.model.generate_asimov(hypo)
    return ProfileLikelihood(asimov_data, self.model.name + '_asimov')


  def save(self, filename : str, flavor : str = None) :
    """Save the likelihood to file

      Saves the likelihood information in a markup file

      Args
        filename: file name to save to
        flavor: markup flavor (currently either 'json' or 'yaml')
    """
    if self.data is not None :
      self.data.save_with_model(filename, flavor)
    else :
      self.model.save(filename, flavor)


  def plot(self, poi_values : dict, channel_names : str = None, only : list = None, exclude : list = None,
           canvas : tuple = (None, None), labels : bool = True, stack : bool = False, figsize=(8,6),
           bin_width : float = None, logy : bool = False, legend : bool = True) :
    return self.model.plot(self.profile_nps(poi_values), data=self.data, channel_names=channel_names, only=only, exclude=exclude,
                           canvas=canvas, labels=labels, stack=stacj, figsize=figsize, bin_width=bin_width, logy=logy, legend=legend)
