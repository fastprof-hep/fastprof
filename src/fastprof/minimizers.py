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
from .model_tools import ParBound, pretty_dict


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
     min_pois (Parameters) : the best-fit NPs stored by :meth:`POIMinimizer.profile_nps`.
     verbosity  (int)  : output level
  """
  def __init__(self, llh : Likelihood, niter : int = 1, floor : float = None, verbosity : int = 0) :
    """Initialize the POIMinimizer object

      Args:
        niter : number of iterations to perform when minimizing over NPs
        floor :  minimal event yield to use in the NLL computation (see
            :meth:`.Model.nll` for details).
        verbosity: the output level
    """
    self.llh = llh
    self.niter = niter
    self.floor = floor
    self.verbosity = verbosity
    self.prof = None
    self.min_nll = None
    self.min_pois = None
    self.set_pois()

  def clone(self) :
    pass

  @abstractmethod
  def minimize(self, init_pars : np.ndarray = None) -> float :
    """Abstract method to perform POI minimization

      This method needs to be implemented in derived classes. It performs
      the POI minimization starting at the provided hypothesis and returns
      the best-fit NLL.

      Args:
         init_pars : initial values for the minimization
      Returns:
         best-fit NLL
    """
    pass

  def set_pois(self, init_pois : dict = None, bounds : list = None,
               hypo : dict = None, fix_hypo : bool = False) -> 'POIMinimizer' :
    """Set POI information

      Initial value and range information for the POIs is copied from either
      the POI objects in the model, or the provided arguments.
      If `hypo` is not None, override the POI values by those in the hypo.
      If `fix_hypo` is True, also set constant the POIs in the hypo.

      Args:
        model : the model to copy from
        init_pars : 
        bounds : a list of ParBounds
      Returns:
        self
    """
    # take the initial values from `init_pois` if not None, and else from the model initial values
    self.init_pois = self.llh.initial_values()
    if init_pois is not None :
      for par, val in init_pois.items() : self.init_pois[par] = val
    if hypo is not None : # overrride the init_poi values with those in the hypo
      for par, val in hypo.items() : self.init_pois[par] = val
    # take the bounds from the likelihood
    self.bounds = { poi.name : ParBound(poi.name, poi.min_value, poi.max_value) for poi in self.llh.pois.values() }
    # and override with the ones provided as argument
    if bounds is not None :
      for bound in bounds :
        if bound.par not in self.llh.pois : continue
        self.bounds[bound.par] = ParBound(bound.par, bound.min_value, bound.max_value)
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
    for par, val in parvals.items() :
      self.bounds[par] = ParBound(par, val, val)
      self.init_pois[par] = val


  def free_pois(self) -> list :
    """Provide the list of free parameters
    
      Returns :
        the list of free parameters in the fit
    """
    if self.init_pois is None : return None
    return [ poi for poi in self.llh.pois if poi not in self.bounds or not self.bounds[poi].is_fixed() ]



# -------------------------------------------------------------------------
class OptiMinimizer (POIMinimizer) :
  """POI Minimizer using scipy.optimize algorithms

  Implementation of :class:`POIMinimizer` using the scipy.optimize
  routines.

  Attributes:
     prof     (NPMinimizer) : NP minimizer object
     method     (str)       : optimization algorithm to apply
     alt_method (str)       : alternate optimization algorithm to apply if the
                              primary one (given by the `method` attribute) fails.
  """
  def __init__(self, llh : Likelihood, method : str = None, niter : int = 1, floor : float = 1E-7,
               alt_method : str = None, force_num_grad : bool = False, verbosity : int = 0, ftol : float = 1E-5, gtol : float = 1E-5) :
    """Initialize the POIMinimizer object

      Args:
         method     : optimization algorithm to apply
         niter      : number of iterations to perform when minimizing over NPs
         floor      : minimal event yield to use in the NLL computation (see
                      :meth:`.Model.nll` for details).
         alt_method : alternate optimization algorithm to apply if the
                      primary one (given by the `method` attribute) fails.
         verbosity: the output level
    """
    super().__init__(llh, niter, floor, verbosity)
    self.method = method
    self.alt_method = alt_method
    self.force_num_grad = force_num_grad
    self.ftol = ftol
    self.gtol = gtol


  def clone(self, new_llh : Likelihood = None) :
    """Clone the minimizer

      Returns:
         a deep copy of the minimizer
    """
    cloned = OptiMinimizer(self.llh, self.method, self.niter, self.floor, self.alt_method, self.force_num_grad, self.verbosity, self.ftol, self.gtol)
    if new_llh is not None :
      cloned.llh = new_llh
      cloned.set_pois()
    return cloned


  def minimize(self, init_pars : np.ndarray = None) -> float :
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

      Returns:
         NLL at minimum
    """
    current_hypo = init_pars if init_pars is not None else self.llh.poi_array(self.init_pois)
    free_pars = [ bound.par for bound in self.bounds.values() if bound.is_free() ]
    free_idxs = [ i for i, bound in enumerate(self.bounds.values()) if bound.is_free() ]
    x0     = [ self.init_pois[bound.par] for bound in self.bounds.values() if bound.is_free() ]
    bounds = [ bound.bounds()            for bound in self.bounds.values() if bound.is_free() ]
    if len(x0) == 0 and self.method != '' :
      if self.verbosity > 0 : print("== OptiMinimizer: No free parameter of interest, will just evaluate the likelihood.")
      self.method = ''
      self.min_pois = {}
      self.min_hypo = dict(self.init_pois) # full hypo, including fixed POIs
      self.nfev = 0
      self.min_nll = self.llh.nll(self.init_pois)
      return self.min_nll
    if self.method is None : self.method = 'scalar' if len(x0) == 1 else 'L-BFGS-B'
    if len(x0) > 1 and self.method == 'scalar' :
      print("== OptiMinimizer: cannot use method 'scalar' for multiple POIs, switching to 'L-BFGS-B'.")
      self.method = 'L-BFGS-B'

    def update_current_hypo(pois) :
      current_hypo[free_idxs] = pois
    def objective(pois) :
      update_current_hypo(pois)
      result = self.llh.nll(current_hypo)
      if self.verbosity > 0 and (result is None or np.isinf(result)) :
        print(f'ERROR: failed to evaluate the likelihood (NLL = {result}) for parameter values:')
        print('POIs')
        print(pretty_dict({free_pars[i] : f'{current_hypo[i]:10g}' for i in free_idxs }, prefix='  '))
        print('NPs')
        print(pretty_dict(self.llh.nps(current_hypo), prefix='  '))
      if self.verbosity > 1 :
        print(f'== OptiMinimizer: computed NLL = {result} for parameter values:')
        print(pretty_dict({free_pars[i] : f'{current_hypo[i]:10g}' for i in free_idxs }, prefix='  '))
      return result
    def jacobian(pois) :
      update_current_hypo(pois)
      grad = self.llh.gradient(current_hypo)
      jacobian = grad[free_idxs] if grad is not None else None
      if self.verbosity > 1 :
        print(f'== OptiMinimizer: computed jacobian = {jacobian} for parameter values:')
        print(pretty_dict({free_pars[i] : f'{current_hypo[i]:10g}' for i in free_idxs }, prefix='  '))
      return jacobian

    jac = jacobian if self.llh.gradient(self.init_pois) is not None and self.force_num_grad is False else None
    if self.verbosity > 0 :
      if jac is None :
        print("== OptiMinimizer: closed-form jacobian not available, will evaluate it numerically.")
      else:
        print("== OptiMinimizer: using closed-form jacobian.")
    if self.method == 'scalar' :
      bound = bounds[0]
      if self.verbosity > 0 : print("== OptiMinimizer: minimizing using scalar method 'bounded' in range %s" % str(bound))
      self.result = scipy.optimize.minimize_scalar(objective, bounds=bound, method='bounded', options={'xatol': 1e-5 })
    elif self.method == 'SLSQP':
      if self.verbosity > 0 :
        print("== Optimizer: minimizing the following parameters using method 'SLSQP' :")
        print(pretty_dict({bound.par : '%10g (%s)' % (self.init_pois[bound.par], str(bound)) for bound in self.bounds.values() }, prefix='  '))
      self.result = scipy.optimize.minimize(objective, x0=x0, bounds=bounds, method='SLSQP', jac=jac, options={'ftol': self.ftol })
    elif self.method == 'L-BFGS-B':
      if self.verbosity > 0 :
        print("== OptiMinimizer: minimizing the following parameters using method 'L-BFGS-B' :")
        print(pretty_dict({bound.par : '%10g (%s)' % (self.init_pois[bound.par], str(bound)) for bound in self.bounds.values() }, prefix='  '))
      self.result = scipy.optimize.minimize(objective, x0=x0, bounds=bounds, method='L-BFGS-B', jac=jac, options={'gtol': self.gtol, 'ftol': self.ftol })
    else :
      raise ValueError('OptiMinimizer: unknown method %s.' % self.method)
    #print('Optimizer: done ----------------')
    if not self.result.success :
      print('== OptiMinimizer: Minimization failed, details below')
      print(dir(self.result))
      if hasattr(self.result, 'x')       : print('x       =', self.result.x)
      if hasattr(self.result, 'fun')     : print('fun     =', self.result.fun)
      if hasattr(self.result, 'nit')     : print('nit     =', self.result.nit)
      if hasattr(self.result, 'nfev')    : print('nfev    =', self.result.nfev)
      if hasattr(self.result, 'status')  : print('status  =', self.result.status)
      if hasattr(self.result, 'success') : print('success =', self.result.success)
      if hasattr(self.result, 'message') : print('message =', self.result.message)
      print(f'ftol = {self.ftol}, gtol = {self.gtol}')
      return None
    min_poi_values = self.result.x if isinstance(self.result.x, np.ndarray) else np.array([self.result.x], dtype=float)
    self.min_pois = { free_par : min_poi_values[i] for i, free_par in enumerate(free_pars) } # only free parameters
    update_current_hypo(self.result.x)
    self.min_nll = self.llh.nll(current_hypo)
    self.min_hypo = dict(self.init_pois) # full hypo, including fixed POIs
    for par, val in self.min_pois.items() : self.min_hypo[par] = val
    self.nfev = self.result.nfev
    if self.method == 'L-BFGS-B':
      self.covmat = self.result.hess_inv.todense() # get a dense representation of the Hessian inverse with only free POIs
      self.ervals = np.sqrt(self.covmat.diagonal())
      self.errors = { free_par : err for free_par, err in zip(free_pars, self.ervals) }
      self.cormat = (self.covmat.T / self.ervals).T / self.ervals
    else :
      self.covmat = None
      self.cormat = None
      self.errors = None
    return self.min_nll
