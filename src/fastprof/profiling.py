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


  def pq_einsum(self, hypo : Parameters) -> (np.ndarray, np.ndarray) :
    """Non-public helper function to compute minimization inputs

      Computes the matrix P and the vector Q that enter into the
      lienar equation providing the best-fit NP balues

      Args:
         hypo : the POI hypothesis at which to perform the minimization
      Returns:
         the pair (P, Q)
    """
    model = self.data.model
    n_nom = model.n_exp(hypo)
    # i : bin index
    # k,l : sample indices
    # a,b,c : NP indices
    impacts = model.impacts
    # print('njpb', model.nbins_poisson, model.nbins_gaussian, model.nbins)
    if model.nbins_poisson > 0 :
      (p_pois, q_pois) = self.pq_einsum_poisson (n_nom[:,:model.nbins_poisson], self.data.counts[:model.nbins_poisson], impacts[:,:model.nbins_poisson,:])
    else :
      (p_pois, q_pois) = (np.zeros((model.nnps, model.nnps)), np.zeros(model.nnps))
    if model.nbins_gaussian > 0 :
      (p_gaus, q_gaus) = self.pq_einsum_gaussian(n_nom[:,model.nbins_poisson:], self.data.counts[model.nbins_poisson:], impacts[:,model.nbins_poisson:,:])
    else :
      (p_gaus, q_gaus) = (np.zeros((model.nnps, model.nnps)), np.zeros(model.nnps))
    # print('njpb', p_pois, q_pois, p_gaus, q_gaus, model.constraint_hessian, model.constraint_hessian.dot(hypo.nps - self.data.aux_obs))
    p = p_pois + p_gaus + model.constraint_hessian
    q = q_pois + q_gaus + model.constraint_hessian.dot(hypo.np_values - self.data.aux_obs)
    if self.verbosity > 4 :
      print('== Profiler: using profile matrices')
      print('P_pois = \n', p_pois)
      print('P_gaus = \n', p_gaus)
      print('C      = \n', model.constraint_hessian)
      print('Q_pois = \n', q_pois)
      print('Q_gaus = \n', q_gaus)
      print('C.daux = \n', model.constraint_hessian.dot(hypo.np_values - self.data.aux_obs))
    return (p,q)


  def pq_einsum_poisson(self, n_nom : np.ndarray, obs : np.ndarray,impacts : np.ndarray) -> (np.ndarray, np.ndarray) :
    """Non-public helper function to compute minimization inputs for Poisson channels

      The P and Q matrices (see previous method) take separate contributions from
      channels with Poisson and Gaussian distributions. This function
      computes the Poisson contributions.

      The `obs` and `impacts` arguments are passed so that they can be computed
      only once and then used twice for the Poisson and Gaussian contributions

      Args:
         hypo : the POI hypothesis at which to perform the minimization
         obs : the observed event yields
         impacts : the NP impact values
      Returns:
         the pair (P, Q) for Poisson channels
    """
    # i : bin index
    # k,l : sample indices
    # a,b : NP indices
    t_nom = n_nom.sum(axis=0)
    delta_obs = t_nom - obs
    ratio_nom = n_nom / t_nom
    ratio_impacts = np.einsum('ki,kia->ia', ratio_nom, impacts, optimize=self.optimize_einsum)
    if self.verbosity > 5 :
      print('== Profiler: using Poisson profile matrices')
      print('t_nom = \n', t_nom)
      print('delta_obs = \n', delta_obs)
      print('ratio_nom = \n', ratio_nom)
      print('ratio_impacts = \n', ratio_impacts)
    q = np.einsum('i,ia->a', delta_obs, ratio_impacts, optimize=self.optimize_einsum)
    p = np.einsum('i,ia,ib->ab', obs, ratio_impacts, ratio_impacts, optimize=self.optimize_einsum)
    return (p,q)


  def pq_einsum_gaussian(self, n_nom : np.ndarray, obs : np.ndarray, impacts : np.ndarray) -> (np.ndarray, np.ndarray) :
    """Non-public helper function to compute minimization inputs for Gaussian channels

      The P and Q matrices (see previous method) take separate contributions from
      channels with Poisson and Gaussian distributions. This function
      computes the Gaussian contributions.

      The `obs` and `impacts` arguments are passed so that they can be computed
      only once and then used twice for the Poisson and Gaussian contributions

      Args:
         hypo : the POI hypothesis at which to perform the minimization
         obs : the observed event yields
         impacts : the NP impact values
      Returns:
         the pair (P, Q) for Gaussian channels
    """
    # i,j : bin indices
    # k,l : sample indices
    # a,b,c : NP indices
    t_nom = n_nom.sum(axis=0)
    delta_obs = t_nom - obs
    hessian = self.data.model.poi_hessian
    n_nom_impacts = np.einsum('ki,kia->ia', n_nom, impacts, optimize=self.optimize_einsum)
    q = np.einsum('ia,ij,j->a', n_nom_impacts, hessian, delta_obs, optimize=self.optimize_einsum)
    p = np.einsum('ia,ij,jb->ab', n_nom_impacts, hessian, n_nom_impacts, optimize=self.optimize_einsum)
    return (p,q)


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
    nps = hypo.np_values - deltas
    self.min_deltas = Parameters(hypo.poi_values, deltas, self.data.model.pois, self.data.model.nps)
    self.min_pars   = Parameters(hypo.poi_values, nps   , self.data.model.pois, self.data.model.nps)
    if self.verbosity > 2 :
      print('== Profiler: for hypo :')
      print(hypo)
      print('obtained deltas = ', deltas)
      print('profiled nps = ', nps)
    return self.min_pars


  def profile_nll(self, hypo : Parameters, floor : float = None) -> float :
    """Compute the best-fit NLL for a given POI hypothesis

      Same as :meth:`Profiler.profile` above, but returns the
      best-fit NLL value instead of the best-fit parameters. The
      best-fit parameters can still be accessed through the
      `min_pars` attribute
      Args:
         hypo  : the POI hypothesis at which to perform the minimization
         floor : minimal event yield to use in the NLL computation (see
         :meth:`.Model.nll` for details).
      Returns:
         The best-fit NLL value
    """
    self.profile(hypo)
    return self.data.model.nll(self.min_pars, self.data, floor=floor)


  def gradient(self, pars : Parameters) -> np.ndarray :
    """Return the derivatives of the negative log-likelihood wrt the POIs

      Output format: 1D np.ndarray of size `npois`.

      Args:
         pars : parameter values at which to compute the likelihood
         data : observed dataset for which to compute the likelihood
      Returns:
         Values of the derivatives of the negative log-likelihood wrt the POIs.
    """

    # The derivative of the NLL is a sum of Poisson and Gaussian terms
    # For Poisson , dNLL/dmu_a = sum_i (G^(a)_i - n_i G^(a)_i)
    # For Gaussian, dNLL/dmu_a = sum_i (G^(a)_ij H_ij (N_i - n_i)
    # where i,j run over bins of the appropriate type
    # N_i the nexp and n_i the observed counts and G^(a)_i is the derivative of N_i wrt POI a.
    model = self.data.model
    reals = model.reals()
    real_vals = model.real_vals(pars)
    n_exps = model.n_exp(pars) # shape = (n_samples, n_bins)
    n_tots = n_exps.sum(axis=0)  # shape = (n_bins)
    abs_grads_p = self.absgrad_n_exp(pars, reals, real_vals, 'p')  # shape = (n_bins, n_pois)
    abs_grads_g = self.absgrad_n_exp(pars, reals, real_vals, 'g')  # shape = (n_bins, n_pois)
    grad_p = None
    grad_g = None
    if abs_grads_p is not None :
      rel_grads_p = self.relgrad_n_exp(abs_grads_p, n_exps, 'p') # shape = (n_bins, n_pois)
      grad_p = (abs_grads_p - rel_grads_p*self.data.counts[:model.nbins_poisson, None]).sum(axis=0)
    if abs_grads_g is not None :
      grad_g = np.linalg.multi_dot((abs_grads_g.T, model.poi_hessian, (n_tots - self.data.counts)[:model.nbins_poisson]))
      if grad_p is None : return grad_g
    if grad_g is None : return grad_p
    return grad_p + grad_g


  def hessian(self, pars : Parameters) -> np.ndarray :
    """Return the Hessian matrix of the negative log-likelihood wrt the POIs

      Output format: 2D np.ndarray of size `npois` x `npois`.

      Args:
         pars : parameter values at which to compute the likelihood
         data : observed dataset for which to compute the likelihood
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
    real_vals = model.real_vals(pars)
    n_exps = model.n_exp(pars) # shape = (n_samples, n_bins)
    n_tots = n_exps.sum(axis=0)  # shape = (n_bins)
    hess_p = None
    hess_g = None
    abs_hess_p = self.abshess_n_exp(pars, reals, real_vals, 'p')  # shape = (n_bins, n_pois, n_pois)
    abs_hess_g = self.abshess_n_exp(pars, reals, real_vals, 'g')  # shape = (n_bins, n_pois, n_pois)
    hess_p = None
    hess_g = None
    if abs_hess_p is not None :
      rel_hess_p  = self.relhess_n_exp(abs_hess_p, n_exps, 'p')      # shape = (n_bins, n_pois, n_pois)
      abs_grads_p = self.absgrad_n_exp(pars, reals, real_vals, 'p')  # shape = (n_bins, n_pois)
      rel_grads_p = self.relgrad_n_exp(abs_grads_p, n_exps, 'p')     # shape = (n_bins, n_pois)
      hess_p = (abs_hess_p - (rel_hess_p - rel_grads_p[:, :, None]*rel_grads_p[:, None, :])*self.data.counts[:, None, None]).sum(axis=0)
    if abs_hess_g is not None :
      abs_grads_p = self.absgrad_n_exp(pars, reals, real_vals, 'p')  # shape = (n_bins, n_pois)
      hess_g = np.einsum('iab,ij,j->ab', abs_hess_g, model.poi_hessian, (n_tots - self.data.counts)[:model.nbins_poisson]) \
             + np.einsum('ia,ij,jb->ab', abs_grad_g, model.poi_hessian, abs_grad_g)
      if hess_p is None : return hess_g
    if hess_g is None : return hess_p
    return hess_p + hess_g


  def absgrad_n_exp(self, pars : Parameters, reals : dict, real_vals : dict, channel_type = 'a') -> np.ndarray :
    """Return the derivatives of event yields wrt POIs

      Output format: 2D np.ndarray of shape `n_bins x n_pois` where `n_bins` is the
      number of Poisson or Gaussian bins (across all Poisson channels) and `n_pois` is the
      number of POIs.

      Args:
         pars : parameter values at which to compute the likelihood
         reals : all real quantities in the model (POIs and Expressions) as {name : obj} dict
         real_values: all real values in the model (POIs and Expressions) as {name : value} dict
         channel_type : 'g' for Gaussian channels, 'p' (or anything else) for Poisson channels.
      Returns:
         Values of the derivatives of event yields wrt POIs
    """
    # samples_tensor makes a tensor with dimensions (n_samples, n_bins, npayload), and here npayload is npois
    # cut_k_exp applies the NP modifications, by element-wise multiplication. To match the tensor dimensions, we
    # truncate it to Poisson bins and add one more dimension ('None')
    model = self.data.model
    absgrad_nom = model.samples_tensor(lambda sample : sample.gradient(model.pois, reals, real_vals), len(model.pois), channel_type)
    if absgrad_nom is None : return None # case of no channels of this type
    k_exp = model.cut_k_exp(pars)[:,model.nbins_poisson:, None] if channel_type == 'g' else model.cut_k_exp(pars)[:,:model.nbins_poisson, None]
    return (absgrad_nom * k_exp).sum(axis=0)


  def relgrad_n_exp(self, grads : np.ndarray, n_exps : np.ndarray, channel_type = 'a') -> np.ndarray :
    """Return the derivatives of event yields wrt POIs divided by the total yield

      Output format: 2D np.ndarray of shape `n_bins x n_pois` where `n_bins` is the
      number of Poisson or Gaussian bins (across all Poisson channels) and `n_pois` is the
      number of POIs.

      Args:
         grads : the absolute gradient returned by absgrad_n_exp
         nexps : expected bin yields (np.ndarray with shape n_samples * n_bins, over all bins)
         channel_type : 'g' for Gaussian channels, 'p' (or anything else) for Poisson channels.
      Returns:
         Values of the derivatives of event yields wrt POIs divided by the total yield
    """
    model = self.data.model
    n = n_exps[:,model.nbins_poisson:] if channel_type == 'g' else n_exps[:,:model.nbins_poisson]
    n_tots = np.sum(n_exps, axis=0)  # shape = (n_bins), after summing over samples
    return np.divide(grads, n_tots[:, None], out=np.zeros_like(grads), where=n_tots[:, None]!=0)


  def abshess_n_exp(self, pars : Parameters, reals : dict, real_vals : dict, channel_type = 'a') -> np.ndarray :
    """Return the second derivatives of event yields wrt POIs

      Output format: 3D np.ndarray of shape `n_bins x n_pois x n_pois` where `n_bins` is the
      number of Poisson or Gaussian bins (across all Poisson channels) and `n_pois` is the
      number of POIs.

      Args:
         pars : parameter values at which to compute the likelihood
         reals : all real quantities in the model (POIs and Expressions) as {name : obj} dict
         real_values: all real values in the model (POIs and Expressions) as {name : value} dict
         channel_type : 'g' for Gaussian channels, 'p' (or anything else) for Poisson channels.
      Returns:
         Values of the second derivatives of event yields wrt POIs
    """
    # samples_tensor makes a tensor with dimensions (n_samples, n_bins, npayload), and here npayload is npois
    # cut_k_exp applies the NP modifications, by element-wise multiplication. To match the tensor dimensions, we
    # truncate it to Poisson bins and add one more dimension ('None')
    model = self.data.model
    abshess_nom = model.samples_tensor(lambda sample : sample.hessian(model.pois, reals, real_vals), (len(model.pois), len(model.pois)), channel_type)
    if abshess_nom is None : return None # case of no channels of this type
    k_exp = model.cut_k_exp(pars)[:,model.nbins_poisson:, None, None] if channel_type == 'g' else model.cut_k_exp(pars)[:,:model.nbins_poisson, None, None]
    return (abshess_nom * k_exp).sum(axis=0)


  def relhess_n_exp(self, hess : np.ndarray, n_exps : np.ndarray, channel_type = 'a') -> np.ndarray :
    """Return the second derivatives of event yields wrt POIs divided by the total yield

      Output format: 3D np.ndarray of shape `n_bins x n_pois x n_pois` where `n_bins` is the
      number of Poisson or Gaussian bins (across all Poisson channels) and `n_pois` is the
      number of POIs.

      Args:
         hess : the absolute Hessian returned by abshess_n_exp
         nexps : expected bin yields (np.ndarray with shape n_samples * n_bins, over all bins)
         channel_type : 'g' for Gaussian channels, 'p' (or anything else) for Poisson channels.
      Returns:
         Values of the second derivatives of event yields wrt POIs divided by the total yield
    """
    model = self.data.model
    n = n_exps[:,model.nbins_poisson:] if channel_type == 'g' else n_exps[:,:model.nbins_poisson]
    n_tots = np.sum(n_exps, axis=0)  # shape = (n_bins), after summing over samples
    return np.divide(hess, n_tots[:, None, None], out=np.zeros_like(hess), where=n_tots[:, None, None]!=0)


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
    pars = Parameters(self.check_pois(poi_values, array_output=True), None, pois=self.model.pois, nps=self.model.nps)
    self.prof_nll = self.prof.profile_nll(pars)
    return self.prof.min_pars


  def eval_nll(self, poi_values : np.ndarray) -> float :
    """Conpute the -2 log L value
      Args:
        poi_values : array of POI values
    """
    self.profile_nps(poi_values)
    if self.verbosity > 2 :
      print(f'== ProfileLikelihood: nll = {self.prof_nll} at par values')
      print(POI.dict_str(self.poi_dict(poi_values)))
    if self.verbosity > 3 : print(self.prof.min_pars)
    return self.prof_nll


  def jacobian(self, poi_values) :
    self.profile_nps(poi_values)
    jacobian = self.prof.gradient(self.prof.min_pars)
    if self.verbosity > 2 :
      print('== ProfileLikelihood: jacobian = ')
      print(POI.dict_str(self.poi_dict(jacobian)))
      print('=- for POI values -----------------')
      print(POI.dict_str(self.poi_dict(poi_values)))
    return jacobian


  def np_values(self) -> dict :
    return self.prof.min_pars.partial_dict(list(self.model.nps.keys()), unscaled_nps = True)


  def asimov(self) :
    asimov_data = self.model.generate_asimov(self.model.expected_pars({ name : 0 for name in self.pois }))
    return ProfileLikelihood(asimov_data, self.model.name + '_asimov')


  def generate(self, poi_values : dict) -> 'ProfileLikelihood' :
    data = self.model.generate_data(self.model.expected_pars(self.check_pois(poi_values, )))
    return ProfileLikelihood(data, self.model.name + '_toy')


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


  def covariance_matrix(self, pois : dict) -> np.ndarray :
    """Return the covariance matrix of the POIs

      Computes the covariance matrix of the POIs at the value specified
      by `pois`.

      Args:
         pois : parameter values at which to compute the covariance
      Returns:
         the covariance matrix of the POIs
    """
    pars = self.model.ref_pars.clone() # start with initial values of POIs, nominal values of NPs
    for poi, val in pois.items() : pars.set(poi, val) # set the POIs we are given (maybe just a subset)
    hess = self.prof.hessian(self.model.expected_pars(pars))
    hess = self.truncate_to_pois(hess, pois)
    try:
      return np.linalg.inv(hess)
    except np.linalg.LinAlgError :
      return None


  def plot(self, pois : dict, channel_names : str = None, only : list = None, exclude : list = None,
           canvas : tuple = (None, None), labels : bool = True, stack : bool = False, figsize=(8,6),
           bin_width : float = None, logy : bool = False, legend : bool = True) :
    return self.model.plot(self.model.expected_pars(pois), data=self.data, channel_names=channel_names, only=only, exclude=exclude,
                           canvas=canvas, labels=labels, stack=stacj, figsize=figsize, bin_width=bin_width, logy=logy, legend=legend)
