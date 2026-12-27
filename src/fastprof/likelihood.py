"""Module containing the building blocks for likelihoods:

  * :class:`POI`, representing model *parameters of interest* (POIs).

  * :class:`Likelihood`, representing a likelihood function

"""

import numpy as np
import json, yaml
from abc import abstractmethod
from inspect import signature, getfullargspec

from .base import Serializable
from .expressions import Expression, Number, SingleParameter

# -------------------------------------------------------------------------
class POI (Serializable) :
  """Class representing a POI of the model

  Stores the information relevant for POIs (see attributes),
  implements markup loading/saving through the :class:`Serializable`
  base class.
  This class represents the POI specification and does not
  store the POI value, uncertainties, etc.

  Attributes:
     name          (str)   : the name of the parameter
     min_value     (float) : the lower bound of the allowed range of the parameter
     max_value     (float) : the upper bound of the allowed range of the parameter
     initial_value (float) : the initial value of the parameter when performing fits to data
     unit          (str)   : the unit in which the parameter is expressed
     description   (str)   : a description string for the object
  """

  def __init__(self, name : str = '', min_value : float = None, max_value : float = None,
               initial_value : float = None,
               unit : str = None, description : str = None) :
    """Initialize object attributes

      Missing arguments are set to None.

      Args:
        name          : the name of the parameter
        min_value     : the lower bound of the allowed range of the parameter
        max_value     : the upper bound of the allowed range of the parameter
        initial_value : the initial value of the parameter when performing fits to data
        unit          : the unit in which the parameter is expressed
        description   : a description string for the object
    """
    self.name = name
    self.description = description
    self.min_value = min_value
    self.max_value = max_value
    self.initial_value = initial_value
    self.unit = unit


  def __str__(self) -> str :
    """Return a description string

      Returns:
        str: the object description
    """
    return 'POI ' + self.string_repr(verbosity = 1)


  def string_repr(self, verbosity : int = 1, pre_indent : str = '', indent : str = '   ') -> str :
    """Return a string representation of the object

      Same as __str__ but with options

      Args:
        verbosity : verbosity of the output
        pre_indent: number of indentation spaces to add to all lines
        indent    : number of indentation spaces to add to fields of this object

      Returns:
        the description string
    """
    unit = ' %s' % self.unit if self.unit is not None else ''
    rep = '%s%s' % (pre_indent,  self.name)
    if verbosity == 1 :
      rep += f' = {self.initial_value}{unit} (min = {self.min_value}{unit} max = {self.max_value}{unit})'
    elif verbosity >= 2 :
      rep += f'\n{pre_indent + indent}initial_value = {self.initial_value}{unit}'
      rep += f'\n{pre_indent + indent}min_value = {self.min_value}{unit}'
      rep += f'\n{pre_indent + indent}max_value = {self.max_value}{unit}'
      rep += f'\n{pre_indent + indent}description = {self.description if self.description is not None else ""}'
    return rep


  def dict_str(poi_dict : dict, indent : str = '') :
    max_length = max([ len(par) for par in poi_dict ])  if len(poi_dict) > 0 else 0
    return indent + ('\n' + indent).join( [ ('%-' + str(max_length) +'s = %8.4f') % (par, val) for par, val in poi_dict.items() ] ) + '\n'


  def load_dict(self, sdict) -> 'POI' :
    """load object information from a dictionary of markup data

      Args:
        sdict: a dictionary containing markup data

      Returns:
        ModelPOI: self
    """
    self.name          = self.load_field('name'         , sdict, self.name, str)
    self.description   = self.load_field('description'  , sdict, None, str)
    self.min_value     = self.load_field('min_value'    , sdict, 0, [int, float])
    self.max_value     = self.load_field('max_value'    , sdict, 0, [int, float])
    self.initial_value = self.load_field('initial_value', sdict, self.initial_value, [int, float])
    self.unit          = self.load_field('unit'         , sdict, None, str)
    return self


  def fill_dict(self, sdict) :
    """Save information to a dictionary of markup data

      Args:
         sdict: a dictionary containing markup data
    """
    sdict['name'] = self.name
    if self.description   is not None : sdict['description']   = self.description
    if self.min_value     is not None : sdict['min_value']     = self.unnumpy(self.min_value)
    if self.max_value     is not None : sdict['max_value']     = self.unnumpy(self.max_value)
    if self.initial_value is not None : sdict['initial_value'] = self.unnumpy(self.initial_value)
    if self.unit          is not None : sdict['unit']          = self.unit



# -------------------------------------------------------------------------
class Likelihood :
  """Class representing a likelihood function

  Represents an abstract likelihood function: returns the (log-)likelihood as a function of POI values.
  Only the POIs are considered as parameters. However the best-fit values and uncertainties of NPs
  can be inspected using the nps() function.

  Attributes:
    name          (str)   : the name of the likelihood
    pois          (dict)  : the POIs, as a { name : POI} dict
    description   (str)   : a description string for the object
 """

  def __init__(self, name = '', pois = None, description : str = None, verbosity : int = 0) :
    """Initialize object attributes
      Args:
        name          : the name of the function
        pois          : list of POI objects for the function
        description   : a description string for the object
        verbosity     : the verbosity level of the output
    """
    self.name = name
    self.pois = { poi.name : poi for poi in pois.values() } if pois is not None else {}
    self.description = description
    self.verbosity = verbosity


  def nll(self, poi_values : dict) -> float :
    """Return the -log L value
      Args:
        poi_values : np.ndarray or { name : value } dictionary of POI values
      Returns:
        the nll value
    """
    poi_array = self.check_pois(poi_values, array_output = True)
    return self.eval_nll(poi_array)


  def check_pois(self, poi_values : dict, array_output = False) :
    """Check if the provided POI values correspond to the declared POIs of the likelihood function
      Args:
        poi_values : np.ndarray or { name : value } dictionary of POI values
        array_output : if True, return a simple array; otherwise (default), a { name : val } dict
      Returns:
        POI values in np.ndarray format
    """
    if isinstance(poi_values, np.ndarray) and len(poi_values) == len(self.pois) :
      return poi_values if array_output else self.poi_dict(poi_values)
    if isinstance(poi_values, (list, tuple)) and len(poi_values) == len(self.pois) :
      return np.array(poi_values, dtype=float) if array_output else self.poi_dict(poi_values)
    if isinstance(poi_values, (float, int)) and len(self.pois) == 1 :
      return np.array([ poi_values ], dtype=float) if array_output else self.poi_dict([ poi_values ])
    if isinstance(poi_values, dict) and poi_values.keys() == self.pois.keys() :
      return self.poi_array(poi_values) if array_output else dict(poi_values)
    raise ValueError(f'ERROR: POI values {poi_values} are invalid for likelihood {self.name}, do not match POIs {chr(10).join(self.pois.keys())}.')


  def poi_array(self, poi_values : dict) -> np.ndarray :
    """Convert POI values from dictionary to array form
      Args:
        poi_values : { name : value } dictionary of POI values
      Returns:
        POI values in np.ndarray format
    """
    if isinstance(poi_values, np.ndarray) : return poi_values
    try :
      return np.array([ poi_values[poi] for poi in self.pois ], dtype=float)
    except Exception as inst :
      print(inst)
      raise KeyError(f"ERROR: provided POI value dict {poi_values} does not match the POIs in likelihood {self.name}: {chr(10).join(self.pois.keys())}.")


  def poi_dict(self, poi_values : np.ndarray) -> dict :
    """Convert POI values from array to dictionary form
      Args:
        poi_values : array of POI values
      Returns:
        POI values in { name : value } dictionary format
    """
    if isinstance(poi_values, dict) : return poi_values
    if len(poi_values) != len(self.pois) :
      raise ValueError(f"ERROR: length of provided POI array {poi_values} does not match the number POIs in likelihood {name}: {chr(10).join(self.pois.keys())}.")
    return { poi : poi_values[i] for i, poi in enumerate(self.pois) }


  def initial_values(self) :
    return { poi.name : poi.initial_value for poi in self.pois.values() }


  def nps(self, poi_values : np.ndarray = None, with_errors : bool = False) :
    """Returns the central values of the NPs, and optionally uncertainties as well

      The 'NPs' in question are any fit parameters apart from the POIs
      declared in the likelihood. This is of course geared towards the
      linear NPs of the ProfileLikelihood implementation, but can in
      principle refer to any other NPs (in the general sense) as well.

      Args:
        poi_values  : array of POI values
        with_errors : if True, also compute the uncertainties on the NPs, otherwise errors are set to None.
      Returns:
        { par_name : { 'value' : par_value, 'error' : par_error } } dict
    """
    if poi_values is None : return self.np_names()
    vals = self.eval_nps(poi_values)
    if with_errors :
      full_hess = self.full_hessian(poi_values)
      try :
        np_variances = np.diag(np.linalg.inv(full_hess))[len(self.pois):]
        np_errs = np.sign(np_variances)*np.sqrt(np.abs(np_variances)) # report negative parabolic errors for negative variances
      except :
        np_errs = np.array( [ np.nan ] * len(vals) )
    else :
      np_errs = np.array( [ None ] * len(vals) )
    nps = { par : { 'value' : vals[par], 'error' : np_errs[i] } for i, par in enumerate(vals) }
    return nps


  def np_names(self) -> list :
    """Returns the list of NP names
      Returns:
        A list of NP name strings
    """
    []


  @abstractmethod
  def eval_nll(self, poi_values : np.ndarray) -> float :
    """Compute the -2 log L value

      Args:
        poi_values : array of POI values
    """
    pass


  @abstractmethod
  def eval_nps(self, poi_values : np.ndarray) -> dict :
    """Returns the central values of the NPs

      Args:
        poi_values  : array of POI values
      Returns:
        { par_name : par_value } dict containing NP values
    """
    pass


  @abstractmethod
  def full_hessian(self, poi_values : np.ndarray) -> np.ndarray :
    """Returns the full (POIs+NPs) Hessian

      Returns:
        2D array of dimension (npois + nnps)^2
    """
    pass


  def gradient(self, poi_values : np.ndarray) -> np.ndarray :
    """Compute the gradient of the negative log likelihood wrt the POIs

      Args:
        poi_values : array of POI values

      Returns:
        Array of size `npois` containing the gradients
    """
    return None


  def hessian(self, poi_values : np.ndarray) -> np.ndarray :
    """Compute the Hessian of the negative log likelihood wrt the POIs

      Args:
        poi_values : array of POI values
      Returns:
        Array of size `npois x npois` containing the second derivatives
    """
    return None


  def covariance_matrix(self, poi_values : np.ndarray, pois : list = None) -> np.ndarray :
    """Return the covariance matrix of the POIs

      Computes the covariance matrix of the POIs at the value specified
      by `pois`.

      Args:
         poi_values : parameter values at which to compute the covariance
         pois : list of POIs to to consider, or None to use all POIs
      Returns:
         the covariance matrix of the POIs
    """
    poi_array = self.check_pois(poi_values, array_output = True)
    if pois is None : pois = self.pois.keys()
    hess = self.hessian(poi_array)
    hess = self.truncate_to_pois(hess, pois)
    try:
      return np.linalg.inv(hess)
    except np.linalg.LinAlgError :
      return None


  def parabolic_errors(self, poi_values : np.ndarray = None, pois : list = None, covmat : np.array = None) -> np.ndarray :
    """Return the parabolic uncertaintiees of the POIs

      Extract the parabolic uncertainties of the POIs
      from the diagonal of the covariance matrix.

      Args:
         poi_values : parameter values at which to compute the covariance
         pois : list of POIs to to consider, or None to use all POIs
      Returns:
         the parabolic uncertaintiees of the relevant POIs
    """
    cov = covmat if covmat is not None else self.covariance_matrix(poi_values, pois)
    pois = pois if pois is not None else self.pois.keys()
    errors = np.sqrt(cov.diagonal())
    return { poi : errors[i] for i, poi in enumerate(pois) }


  def correlation_matrix(self, poi_values : np.ndarray = None, pois : list = None, covmat : np.array = None) -> np.ndarray :
    """Return the correlation matrix of the POIs

      Compute the correlation matrix of the POIs from their
      covariance matrix.

      Args:
         poi_values : parameter values at which to compute the covariance
         pois : list of POIs to to consider, or None to use all POIs
      Returns:
         the correlation matrix of the relevant POIs
    """
    cov = covmat if covmat is not None else self.covariance_matrix(poi_values, pois)
    errors = np.sqrt(cov.diagonal())
    return (cov.T / errors).T / errors


  def generate(self, poi_values) -> 'Likelihood' :
    return None


  def asimov(self) -> 'Likelihood' :
    return None


  def save(self, filename : str, flavor : str = None) :
    """Save the likelihood to file

      Saves the likelihood information in a markup file

      Args
        filename: file name to save to
        flavor: markup flavor (currently either 'json' or 'yaml')
    """
    pass


  def truncate_to_pois(self, array : np.ndarray, pois : list) -> np.ndarray :
    """Truncate an array of size npois x npois to the subarray
       corresponding to the provided subset of POIs

      Args:
        array : the array to be truncated
         pois : a collection of POIs, subset of this likelihoods POI set.
      Returns:
         the truncated array
    """
    if array is None : return None
    nx, ny = array.shape
    all_pois = list(self.pois.keys())
    indices = []
    if nx != ny :
      raise ValueError(f"ERROR: the provided array is not square (shape is {nx}x{ny}).")
    try :
      indices = [ all_pois.index(poi) for poi in pois ]
    except Exception as inst :
      print(inst)
      raise KeyError(f"ERROR: some of the provided parameters are not POIs of this likelihood:\n{chr(10).join([ poi for poi in pois if poi not in all_pois ])} ")
    return (array[indices].T)[indices].T # slice along i in rows, transpose, slide again in columns (which are now rows), and flip back the right way.



# -------------------------------------------------------------------------
class ReparamLikelihood (Likelihood) :
  """Class representing a reparameterized likelihood function

  Represents a likelihood function that is a reparameterized version of another likelihood

  Attributes:
    name          (str)   : the name of the likelihood function
    new_pois      (dict)  : the dict of POI objects for the reparameterized likelihood
    llh           (Likelihood) : the original likelihood
    reparam_eval  (function) : the function mapping the new POIs to the original ones. Returns a dict { old_poi : new_value } of size n_old
    reparam_grad  (function) : the function mapping the new POIs to the original ones. Returns a 2D array of size n_old x n_new
    reparam_hess  (function) : the function mapping the new POIs to the original ones. Returns a 3D array of size n_old x n_new x n_new
    description   (str)   : a description string for the object
 """


  def __init__(self, name : str, llh : Likelihood, new_pois : dict, reparam_eval, reparam_grad = None, reparam_hess = None, description : str = None, verbosity : int = 0) :
    """Initialize object attributes
      Args:
        name          : the name of the reparameterized likelihood
        new_pois      : dict of POI objects for the reparameterized likelihood
        description   : a description string for the object
    """
    super().__init__(name, new_pois, description, verbosity)
    self.llh = llh
    if list(signature(reparam_eval).parameters.keys()) != list(self.pois.keys()) and getfullargspec(reparam_eval).varkw is None :
      raise KeyError(f"The list of POIs for likelihood {self.name}, {list(self.pois.keys())} does not match the signature of the reparameterization eval function {reparam_eval}, {list(signature(reparam_eval).parameters.keys())}.")
    initial_eval = reparam_eval(**{ par.name : par.initial_value for par in self.pois.values() })
    llh.check_pois(initial_eval) # raises an exception if there is a mismatch with the llh POIs
    self.reparam_eval = reparam_eval
    if reparam_grad is not None :
      if list(signature(reparam_grad).parameters.keys()) != list(self.pois.keys()) and getfullargspec(reparam_grad).varkw is None :
        raise KeyError(f"The list of POIs for likelihood {self.name}, {list(self.pois.keys())} does not match the signature of the reparameterization gradient function {reparam_grad}, {list(signature(reparam_grad).parameters.keys())}.")
      initial_grad = np.array(reparam_grad(**{ par.name : par.initial_value for par in self.pois.values() }), dtype=float)
      if initial_grad.shape != (len(llh.pois), len(self.pois)) :
        raise KeyError(f"Cannot compute gradient of likelihood {llh.name} using function {reparam_grad} since the function produced a matrix of shape {initial_grad.shape} when the expected shape is {(len(llh.pois), len(self.pois))}.")
    self.reparam_grad = reparam_grad
    if reparam_hess is not None :
      if list(signature(reparam_hess).parameters.keys()) != list(self.pois.keys()) and getfullargspec(reparam_hess).varkw is None :
        raise KeyError(f"The list of POIs for likelihood {self.name}, {list(self.pois.keys())} does not match the signature of the reparameterization gradient function {reparam_hess}, {list(signature(reparam_hess).parameters.keys())}.")
      initial_hess = np.array(reparam_hess(**{ par.name : par.initial_value for par in self.pois.values() }), dtype=float)
      if initial_hess.shape != (len(llh.pois), len(self.pois), len(self.pois)) :
        raise KeyError(f"Cannot compute Hessian of likelihood {llh.name} using function {reparam_hess} since the function produced a matrix of shape {initial_hess.shape} when the expected shape is {(len(llh.pois), len(self.pois), len(self.pois))}.")
    self.reparam_hess = reparam_hess


  def eval_nll(self, poi_values : np.ndarray) -> float :
    """Conpute the -log L value
      Args:
        poi_values : array or dict of POI values
    """
    if isinstance(poi_values, np.ndarray) : # array case
      pval = self.reparam_eval( *poi_values)
    else : # dict case
      pval = self.reparam_eval(**poi_values)
    nll = self.llh.eval_nll(pval)
    return nll


  def gradient(self, poi_values : np.ndarray) -> np.ndarray :
    if self.reparam_grad is None : return None
    if isinstance(poi_values, np.ndarray) :
      pval = self.reparam_eval( *poi_values)
      grad = self.reparam_grad( *poi_values)
    else :
      pval = self.reparam_eval(**poi_values)
      grad = self.reparam_grad(**poi_values)
    return np.dot(self.llh.gradient(pval), grad)


  def hessian(self, poi_values : np.ndarray) -> np.ndarray :
    if self.reparam_grad is None or self.reparam_hess is None : return None
    if isinstance(poi_values, np.ndarray) :
      pval = self.reparam_eval( *poi_values)
      grad = self.reparam_grad( *poi_values)
      hess = self.reparam_hess( *poi_values)
    else :
      pval = self.reparam_eval(**poi_values)
      grad = self.reparam_grad(**poi_values)
      hess = self.reparam_hess(**poi_values)
    return np.einsum('ia,ij,jb->ab', grad, self.llh.hessian(pval), grad) + np.einsum('i,iab->ab', self.llh.gradient(pval), hess)


  def np_names(self) -> list :
    """Returns the list of NP names
      Returns:
        A list of NP name strings
    """
    self.llh.np_names()


  def eval_nps(self, poi_values : np.ndarray) -> dict :
    """Returns the central values of the NPs

      Args:
        poi_values  : array of POI values
      Returns:
        { par_name : par_value } dict containing NP values
    """
    if isinstance(poi_values, np.ndarray) : # array case
      pval = self.reparam_eval( *poi_values)
    else : # dict case
      pval = self.reparam_eval(**poi_values)
    return self.llh.eval_nps(pval)



  def full_hessian(self, poi_values : np.ndarray) -> np.ndarray :
    """Returns the full (POIs+NPs) Hessian

      Returns:
        2D array of dimension (npois + nnps)^2
    """
    if self.reparam_grad is None or self.reparam_hess is None : return None
    if isinstance(poi_values, np.ndarray) :
      pval = self.reparam_eval( *poi_values)
      grad = self.reparam_grad( *poi_values)
    else :
      pval = self.reparam_eval(**poi_values)
      grad = self.reparam_grad(**poi_values)
    full_hess_base = self.llh.full_hessian(pval)
    nold = grad.shape[0]
    hess_pp = np.einsum('ia,ij,jb->ab', grad, full_hess_base[:nold,:nold], grad)
    hess_pn = np.einsum('ia,ip->ap'   , grad, full_hess_base[:nold,nold:])
    hess_nn = full_hess_base[nold:,nold:]
    full_hess_reparam = np.block([[hess_pp, hess_pn],[hess_pn.T, hess_nn]])
    return full_hess_reparam


  def generate(self, poi_values) -> Likelihood :
    return ReparamLikelihood(self.name + "_toy", self.llh.generate(poi_values), self.pois, self.reparam, 'Toy likelihood for {self.name}')


  def asimov(self) -> 'Likelihood' :
    return ReparamLikelihood(self.name + '_asimov', self.llh.asimov(), self.pois, self.reparam, 'Asimov likelihood of {self.name}')


  def save(self, filename : str, flavor : str = None) :
    """Save the likelihood to file

      Saves the likelihood information in a markup file

      Args
        filename: file name to save to
        flavor: markup flavor (currently either 'json' or 'yaml')
    """
    print(f'WARNING: saving only the base likelihood of reparameterized likelihood {self.name}, not the reparameterization.')
    self.llh.save(filename, flavor)


def reparam_llh(llh : Likelihood, new_pois : dict, reparameterization : dict,
            name : str = 'reparam', description : str = None, verbosity : int = 0) -> ReparamLikelihood :
  """Utility function to create a reparameterized likelihood from a set of expressions

    For each of the old POIs, an expression should be provided, deriving from `Expression`.
    This allows to evaluate the old POIs in terms of the new, and also provides
    gradient and Hessian computations.

    Args
      llh: the base likelihood
      new_pois: the set of new POIs
      reparameterization: expressions for the old POIs in terms of the new POIs
      name: an optional name string for the output likelihood
      description: and optional description string for the output likelihood
      verbosity: an optional verbosity level for the output likelihood
  """
  old_pois = reparameterization.keys()
  reals = { par : SingleParameter(par) for par in new_pois }
  for par in old_pois :
    if isinstance(reparameterization[par], (float, int)) : reparameterization[par] = Number(str(reparameterization[par]), reparameterization[par])
    if isinstance(reparameterization[par], str) : reparameterization[par] = SingleParameter(reparameterization[par])
  def reparam_eval(*new_pois_args, **new_pois_kw) :
    real_vals = { par : new_pois_args[i] for i, par in enumerate(new_pois) } if new_pois_kw == {} else new_pois_kw
    return { par : reparameterization[par].value(real_vals) for par in old_pois }
  def reparam_grad(*new_pois_args, **new_pois_kw) :
    real_vals = { par : new_pois_args[i] for i, par in enumerate(new_pois) } if new_pois_kw == {} else new_pois_kw
    return np.stack([ reparameterization[par].gradient(new_pois, reals, real_vals) for par in old_pois ])
  def reparam_hess(*new_pois_args, **new_pois_kw) :
    real_vals = { par : new_pois_args[i] for i, par in enumerate(new_pois) } if new_pois_kw == {} else new_pois_kw
    return np.stack([ reparameterization[par].hessian(new_pois, reals, real_vals) for par in old_pois ])
  return ReparamLikelihood(name, llh, new_pois, reparam_eval, reparam_grad, reparam_hess, description, verbosity)
