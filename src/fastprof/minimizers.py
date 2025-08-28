"""Module containing the algorithms for negative log-likelihood (NLL) minimization

  The minimization is performed with respect to the model parameters, both
  *parameters of interest* (POIs) and *nuisance parameters* (NPs). They are treated
  differently in the minimization since fastprof models are by definition linear
  in the NPs. Minimization wrt the NPs is therefore a linear problem, while
  minimization wrt POIs is potentially non-linear.

  The code therefore consists of 2 main categories of algorithm:

  * Algorithms that minimize wrt NPs, for a given set of POI values ("profiling").
  * This consists of a single class, :class:`NPMinimizer`, which performs
  * linear minimization.

  * Algorithms that minimize wrt POIs. Since the problem is non-linear there is no
    unique best algorithm for all situations, and several options are implemented:


    * The :class:`OptiMinimizer` class, which use the minimization algorithms in
      :mod:`scipy.optimize`.

    * The :class:`ScanMinimizer` class, which relies on scans of the POI space

    The :class:`OptiMinimizer` class should generally provide the best performance.

    In all cases, the POI minimizers only deal with POIs, and use :class:`NPMinimizer`
    to provide best-fit values of the NPs at each point in POI-space.
    The POI minimizers all derive from the :class:`POIMinimizer` base class, which
    provides a common interface. It implements  in particular the computation of
    :math:`t_{\\mu}` in :meth:`POIMinimizer::tmu`.
"""

import numpy as np
import math
import copy
from scipy.interpolate import InterpolatedUnivariateSpline
import scipy.optimize
from abc import abstractmethod

from .likelihood import POI, Likelihood
from .params import Parameters
from .core import Model, Data
from .model_tools import ParBound


# -------------------------------------------------------------------------
class POIMinimizer :
  """Base class for POI minimizer algorithms

  Provides common pieces for the non-linear minimization
  over POIs.

  Attributes:
     niter (int) : number of iterations to perform when profiling NPs
     floor (float) : minimal event yield to use in the NLL computation (see
         :meth:`.Model.nll` for details).
     init_pois (Parameters) : initial values of the POI minimization
     bounds    (dict) : Bounds on the POIs, as dict of POI name -> ParBound object
     prof (NPMinimizer) : the NP minimization algorithm
     min_nll (float) : the best-fit NLL stored by :meth:`POIMinimizer.profile_nps`.
     min_pars (Parameters) : the best-fit NPs stored by :meth:`POIMinimizer.profile_nps`.
     hypo_nll (float) : the NLL of the fixed-POI fit stored by :meth:`POIMinimizer.tmu`.
     hypo_pars (Parameters) : the best-fit parameters of the fixed-POI fit stored
                              by :meth:`POIMinimizer.profile_nps`.
     hypo_deltas (np.ndarray) : the best-fit deltas of the fixed-POI fit stored by :meth:`POIMinimizer.tmu`.
                                 (see :meth:`NPMinimizer.profile` for the definition of the deltas)
     free_nll (float) : the NLL of the firee-POI fit stored by :meth:`POIMinimizer.tmu`.
     free_pars (Parameters) : the best-fit parameters of the free-POI fit stored
                              by :meth:`POIMinimizer.profile_nps`.
     free_deltas (np.ndarray) : the best-fit deltas of the free-POI fit stored by :meth:`POIMinimizer.tmu`.
                                (see :meth:`NPMinimizer.profile` for the definition of the deltas)
     tmu_debug (float) : stores the raw value of `tmu` for debugging purposes
     verbosity  (int)  : output level
  """
  def __init__(self, niter : int = 1, floor : float = None, verbosity : int = 0) :
    """Initialize the POIMinimizer object

      Args:
        init_pois: the initial values of the POIs in the fit
        bounts: a dict of {(par_name, ParBound} pairs giving the parameter bounds
        niter : number of iterations to perform when minimizing over NPs
        floor :  minimal event yield to use in the NLL computation (see
            :meth:`.Model.nll` for details).
        verbosity: the output level
    """
    self.niter = niter
    self.floor = floor
    self.init_pois = None
    self.bounds = None
    self.prof = None
    self.min_nll = None
    self.min_pars = None
    self.hypo_nll = None
    self.hypo_pars = None
    self.hypo_deltas = None
    self.free_nll = None
    self.free_nll = None
    self.free_deltas = None
    self.tmu_debug = 0
    self.verbosity = verbosity

  def clone(self) :
    pass

  @abstractmethod
  def minimize(self, llh : Likelihood, init_pois : dict = None) -> float :
    """Abstract method to perform POI minimization

      This method needs to be implemented in derived classes. It performs
      the POI minimization starting at the provided hypothesis and returns
      the best-fit NLL.

      Args:
         data : dataset for which to compute the NLL
         init_pars : initial value (of POIs and NPs) for the minimization
      Returns:
         best-fit NLL
    """
    pass

  def set_pois(self, llh : Likelihood, init_pois : dict = None, bounds : list = None,
               hypo : dict = None, fix_hypo : bool = False) -> 'POIMinimizer' :
    """Set POI information

      Initial value and range information for the POIs is copied from either
      the ModelPOI objects in the model, or the provided arguments.
      If `hypo` is not None, override the POI values by those in the hypo.
      If `fix_hypo` is True, also set constant the POIs in the hypo.

      Args:
        model : the model to copy from
        init_pars : 
        bounds : a list of ParBounds
      Returns:
        self
    """
    # take the initial values from `init_pars` if not None, and else from the model `ref_pars`
    self.init_pois = llh.initial_values() if init_pois is None else dict(init_pois)
    if hypo is not None : # overrride the init_poi values with those in the hypo
      for par, val in hypo.items() : self.init_pois[par] = val
    # take the bounds from the model
    self.bounds = { poi.name : ParBound(poi.name, poi.min_value, poi.max_value) for poi in llh.pois.values() }
    # and override with the ones provided as argument
    if bounds is not None :
      for bound in bounds : self.bounds[bound.par] = ParBound(bound.par, bound.min_value, bound.max_value)
    if fix_hypo :
      for poi in hypo : self.bounds[poi] = ParBound(poi, hypo[poi], hypo[poi]) # define 0-width bounds for fixed pars
    for bound in self.bounds.values() : # ensure the initial values are compatible with the bounds
      if not bound.test_value(self.init_pois[bound.par]) :
        print("Warning: resetting initial value of POI '%s' to %g (from %g) to ensure it verifies bound %s." 
              % (bound.par, (bound.min_value + bound.max_value)/2, self.init_pois[bound.par], str(bound)))
        self.init_pois[bound.par] = (bound.min_value + bound.max_value)/2
    return self

  def set_constant(self, parvals : dict) :
    """Set parameters to be constant

      Set the specified parameters to be constant at the 
      provided values.

      Args:
        parvals : { par_name :value } pairs providing the parameters and values.
    """
    for par, val in parvals.items() : self.bounds[par] = ParBound(par, val, val)

  def free_pois(self) -> list :
    """Provide the list of free parameters
    
      Returns :
        the list of free parameters in the fit
    """
    if self.init_pois is None : return None
    return [ poi for poi in self.init_pois.model.pois if poi not in self.bounds or not self.bounds[poi].is_fixed() ]


  def tmu(self, hypo : dict, llh : Likelihood, init_pois : dict = None) -> float :
    """Computes the :math:`t_{\\mu}` likelihood ratio (LR) test statistic

      The computation requires two steps:
      * Evaluating the likelihood for the specified POI hypothesis
      * Evaluating the minimum of the likelihood over the allowed POI range.

      The method performs both in turn, and stored the results as class
      attributes. The :math:`t_{\\mu}` value is computed from the difference
      in the best-fit NLL values of the two minimizations listed above.

      Args:
         hypo      : A set of POI and NP values defining the hypothesis
         llh       : the likelihood function
         init_pois : initial value of the POIs for the minimization
      Returns:
         best-fit parameters
    """
    # Free fit initialization: do not fix the hypo (free hypo POIs)
    self.set_pois(llh, init_pois=init_pois, bounds=None, hypo=hypo, fix_hypo=False)
    # Hypo fit initialization : fix the hypo (fixed hypo POIs)
    hypo_min = self.clone() # the minimizer for the hypo fit
    hypo_min.set_pois(llh, init_pars=init_hypo, bounds=None, hypo=hypo, fix_hypo=True)
    # Hypo fit
    if hypo_min.minimize(data) is None : return None
    self.hypo_nll = hypo_min.min_nll
    self.hypo_pois = hypo_min.min_pois
    self.hypo_other_pars = hypo_min.min_other_pars
    # Free fit
    if self.minimize(data) is None : return None
    self.free_nll = self.min_nll
    self.free_pois = self.min_pois
    self.free_other_pars = self.min_other_pars
    tmu = 2*(self.hypo_nll - self.free_nll)
    if tmu < 0 :
      if tmu < -1E-10 :
        print('Warning: computed negative tmu = %g !' % tmu)
        if tmu < -5 :
          print('Hypothesis definition   :', hypo)
          print('Hypothesis fit result   :', self.hypo_pois)
          print('Free fit starting value :', init_hypo)
          print('Free fit result         :', self.free_pois)
        self.tmu_debug = tmu
      tmu = 0
    return tmu


# -------------------------------------------------------------------------
class OptiMinimizer (POIMinimizer) :
  """POI Minimizer using scipy.optimize algorithms

  Implementation of :class:`POIMinimizer` using the scipy.optimize
  routines.

  Attributes:
     prof     (NPMinimizer) : NP minimizer object
     init_pois  (Parameters)  : Initial values for the POI optimization
     bounds     (dict)        : Bounds on the POIs, as a dict mapping the
                                POI name to a (min, max) pair
     method     (str)         : optimization algorithm to apply
     alt_method (str)         : alternate optimization algorithm to apply if the
                                primary one (given by the `method` attribute) fails.
  """
  def __init__(self, method : str = 'scalar', niter : int = 1, floor : float = 1E-7,
               alt_method : str = None, force_num_jac : bool = False, verbosity : int = 0) :
    """Initialize the POIMinimizer object

      Args:
         method     : optimization algorithm to apply
         init_pois  : initial values of the POI minimization
         bounds     : Bounds on the POIs, as list of (min, max) pairs
         niter      : number of iterations to perform when minimizing over NPs
         floor      : minimal event yield to use in the NLL computation (see
                      :meth:`.Model.nll` for details).
         alt_method : alternate optimization algorithm to apply if the
                      primary one (given by the `method` attribute) fails.
         verbosity: the output level
    """
    super().__init__(niter, floor, verbosity)
    self.method = method
    self.alt_method = alt_method
    self.force_num_jac = force_num_jac
    self.prof = None

  def clone(self) :
    """Clone the minimizer

      Returns:
         a deep copy of the minimizer
    """
    return OptiMinimizer(self.method, self.niter, self.floor, self.alt_method, self.verbosity)

  def minimize(self, llh : Likelihood, init_pois : dict = None) -> float :
    """Minimization over POIs

      The method implements two algorithms by default:

      * For the case of a single POI, the *bounded* method of
        :meth:`scipy.optimize.minimize_scalar` is used. This
        does not make use of the `init_pois` values, and only
        relies on the bounds provided by the `bounds` attribute.

      * For mutiple POIs, the *L-BFGS-B* gradient descent method
        is used, making use of the Jacobian expressions provided
        by the model.

      Other methods can be used by changing the `method` parameter.

      Args:
         llh : Likelihood function to minimize
         init_pois : initial value (of POIs and NPs) for the minimization
      Returns:
         NLL at minimum
    """
    if init_pois is not None or self.init_pois is None or self.bounds is None :
      self.set_pois(data.model, init_pois)
    current_hypo = dict(self.init_pois)
    free_indices = [ i for i, bound in enumerate(self.bounds.values()) if bound.is_free() ]
    x0     = [ self.init_pois[bound.par] for bound in self.bounds.values() if bound.is_free() ]
    bounds = [ bound.bounds()            for bound in self.bounds.values() if bound.is_free() ]
    if len(x0) == 0 and self.method != '' :
      if self.verbosity > 0 : print("== OptiMinimizer: No free parameter of interest, will just evaluate the likelihood.")
      self.method = ''
      self.min_pois = []
      self.nfev = 0
      return llh.nll(self.init_pois)
    if len(x0) > 1 and self.method == 'scalar' :
      print("== OptiMinimizer: cannot use method 'scalar' for multiple POIs, switching to 'L-BFGS-B'.")
      self.method = 'L-BFGS-B'

    def objective(pois) :
      return self.llh.nll(pois)
    def jacobian(pois) :
      return self.llh.jacobian(pois)
    jac = jacobian if self.llh.nll(self.init_pois) is not None and self.force_num_jac is False else None
    if self.verbosity > 0 :
      if jac is None :
        print("== OptiMinimizer: closed-form jacobian not available, will evaluate it numerically.")
      else:
        print("== OptiMinimizer: using closed-form jacobian.")
    if self.method == 'scalar' :
      bound = bounds[0]
      if self.verbosity > 0 : print("== OptiMinimizer: minimizing using scalar method 'bounded' in range %s" % str(bound))
      self.result = scipy.optimize.minimize_scalar(objective, bounds=bound, method='bounded', options={'xatol': 1e-5 })
    elif self.method == 'CG':
      if self.verbosity > 0 : print("== Optimizer: using method 'scalar' in range %s" % str(bound))
      self.result = scipy.optimize.minimize(objective, x0=x0, bounds=bounds, method='CG', jac=jac, options={'gtol': 1e-5, 'ftol':1e-5 })
    elif self.method == 'L-BFGS-B':
      if self.verbosity > 0 :
        print("== OptiMinimizer: minimizing the following parameters using method 'L-BFGS-B' :")
        for bound in self.bounds.values() : print('%10s = %10g (%s)' % (bound.par, self.init_pois[bound.par], str(bound)))
      self.result = scipy.optimize.minimize(objective, x0=x0, bounds=bounds, method='L-BFGS-B', jac=jac, options={'gtol': 1e-5, 'ftol':1e-5 })
    else :
      raise ValueError('Optiminimizer: unknown method %s.' % self.method)
    #print('Optimizer: done ----------------')
    if not self.result.success :
      print('Minimization failed, details below')
      print(dir(self.result))
      print('Current NPs:')
      print(self.min_pars)
      if hasattr(self.result, 'x')       : print('x       =', self.result.x)
      if hasattr(self.result, 'fun')     : print('fun     =', self.result.fun)
      if hasattr(self.result, 'status')  : print('status  =', self.result.status)
      if hasattr(self.result, 'message') : print('message =', self.result.message)
      return None
    self.min_nll = self.result.fun
    self.min_pois = self.result.x if isinstance(self.result.x, np.ndarray) else np.array([self.result.x])
    self.nfev = self.result.nfev
    if self.method == 'L-BFGS-B': 
      self.covmat = self.result.hess_inv.todense() # may not be available for
      self.errors = np.sqrt(self.covmat.diagonal())
      self.cormat = (self.covmat.T / self.errors).T / self.errors
    return self.min_nll

  def tmu(self, hypo : dict, llh : Likelihood, init_hypo : Parameters = None) -> float :
    """Computes the :math:`t_{\\mu}` profile-likelihood ratio (PLR) test statistic

      This method overrides the default in :class:`POIMinimizer` by adding support
      for an alternate method, specified in the `alt_method` attribute.
      If the primary method fails, this one is tried instead.

      Args:
         hypo      : POI hypothesis used for the fixed-POI minimization
         llh       : the likelihood function
         init_hypo : initial value (of POIs and NPs) for the minimization
      Returns:
         best-fit parameters
    """
    tmu = super().tmu(hypo, llh, init_hypo)
    if tmu == 0 and self.tmu_debug < 0 :
      if self.alt_method != None :
        print('Warning: tmu computation failed (tmu < 0) with method %s, repeating with alternate method %s.' % (self.method, self.alt_method))
        self.method = self.alt_method
        self.alt_method = None
        return self.tmu(hypo, llh, init_hypo)
    return tmu
