"""Module containing the building blocks for fastprof models:

  * :class:`Sample` objects, each defining a contribution to a channel from an individual physics process.
  
  Each object contains expected event yields and a normalization factor that is an arbitrary
  function of the model POIs and NPs.
  
  The separation between samples is typically based on the need for separate normalization factors
  (samples with identical scaling factors can be merged without changing the model behavior).
"""

from .base import Serializable
from .norms import Norm, FixedNorm
import numpy as np
from abc import abstractmethod
import copy


# -------------------------------------------------------------------------
class Sample(Serializable) :
  """Class representing a model sample

  Samples represent the contribution from a given process to a
  :class:`Channel`.

  It provides the following:

  * An overall normalization term, which is a function of the
    model POIs (see :class:`ModelPOI`) and NPs (see :class:`ModelNP`)

  * An expected event yield for each channel bin

  * The relative variation of the per-bin yields with each model NP
    (see :class:`ModelNP`)

  For the general case of a multi-bin sample, the bin yields are computed as

     yields = (norm/nominal_norm) * nominal_yields

  The norm gives the overall normalization factor (often driven by a parameter)
  while nominal_yields gives the bin distribution. Often the nominal yields are
  normalized to their value at norm=1, which makes norm a simple scaling factor
  on top of the yields. In other cases (e.g. if norm is a cross-section), the
  yields are normalized to a specific value of the norm, which is specified using
  nominal_norm. All this works out as expected following the formula above.
  If nominal_norm is not specified, it is assumed to be 1 by default. Conversely,
  if nominal_norm is 1 then it is not written out to the model spec for conciseness.

  For the single-bin case, things can be simplified further since in principle the
  norm itself is sufficient so specify the (single) yield. The nominal_yieldss
  does not need to be specified in this case, and is assumed to be [1]. Together
  with nominal_norm=1, this makes the norm the only useful parameter. Again, the
  nominal_yields is not written to the spec in this case to keep things simple.

  Finally, in 1-bin cases where the nominal_yields happens to be != 1, the spec is
  written by absorbing nominal_yields in the norm when possible (i.e. when it is fixed
  number).

  Attributes:
     name          (str) : the name of the sample
     norm_expr     (str) : a string defining the normalization term
          as a function of the POIs and NPs
     nominal_norm  (float) : the nominal value of the normalization term,
          for which the expected yields are given. This can be set using
          a) An explicit nominal_norm value in the spec.
          b) If no explicit value is given, try to evaluate it as an expression,
             using the *initial_value* of POIs and *nominal value* of NPs.
          c) If this fails, set it to 1 with a warning
         In all cases the norm should be strictly positive, or an error is thrown.
     nominal_yields (:class:`np.ndarray`) :
          the nominal per-bin yields, provided as an 1D np.array with
          a size equal to the number of channel bins
     impacts (dict) : the relative variations in the per-bin yields
          corresponding to :math:`n\\sigma` variations
          in the value of each NP; provided as a python dict
          with format { np_name: np_impacts } with the impacts provided
          as a list (over bins) of small dicts { nsigmas : relative_variation }
          for all the known variations.
     norm_impacts : same as impacts, but for providing the implicit impacts
                    coming from the norm. Only for the case where the norm is an NP,
                    or an expression involving NPs. Filled in post-init phase.
     channel : reference to the channel this sample is part of (set when the channel
               defines the sample)
  """

  def __init__(self, name : str = '', norm : Norm = None, nominal_norm : float = None,
               nominal_yields : np.ndarray = None, impacts : dict = None) :
    """Create a new Sample object

      Args:
         name: sample name
         norm: object describing the sample normalization
         nominal_norm: value of the normalization factor for which the nominal yields are provided
         nominal_yields: nominal event yields for all channel bins (np. array of size `nbins`)
         impacts: relative change of the nominal event yields for each NP (see class description for format)
    """
    self.name = name
    self.norm = norm
    self.nominal_norm = nominal_norm
    self.nominal_yields = nominal_yields
    self.impacts = impacts if impacts is not None else {}
    self.norm_impacts = {}
    self.channel = None


  def clone(self) :
    """Return a clone of the object

      Performs a deep-copy of the numpy arrays, but just a shallow copy
      of the normalization object.

      Returns:
        the new clone
    """
    return Sample(self.name, self.norm, self.nominal_norm, np.array(self.nominal_yields, dtype=float), copy.deepcopy(self.impacts))


  def set_np_data(self, nps : list, reals : dict, real_vals : dict, verbosity : int = 0) :
    """Post-initialization update based on model NPs

    The function performs a couple of updates that require passing
    the model NPs, which isn't available at initialization time.
    It is called by the model just before the sample data is loaded,
    in :meth:`fastprof.Model.set_internal_vars`.
    
    The updates are
    
    * Update the nominal yields : if `None`, we assume there is just one bin,
      and that the content matches the nominal norm (as would be the case if
      the normalization is a raw number of events)
    
    * Update the `self.impacts` array, which stores the impact of all known NPs.
      This is first loaded from markup or specified in the constructor, and should
      list all NPs. However the impact of NPs which enter only the normalization
      can be deduced directly, if the normalization has a simple form. The
      function sets these 'implicit' impacts if they are not present (if already defined,
      they are not overwritten).
    
    Args:
      nps : list of all model NPs
      reals : list of all real value objects in the model
      real_vals : list of the current numerical values of each real.
      verbosity : verbosity level of the output
    """
    if self.nominal_norm <= 0 or self.nominal_norm == np.nan or self.nominal_norm == np.inf :
      raise ValueError(f"Norm of sample '{self.name}' in channel '{self.channel_name()}' is defined as '{self.norm}' and evaluates to invalid value {self.nominal_norm}. Please provide a valid nominal_norm definition, or check that the initial values of POIs and nominal values of NPs are properly set.")
    for par in nps :
      if par.name in self.impacts : continue
      imp_impact = self.norm.implicit_impact(par, reals, real_vals)
      if imp_impact is None : continue
      self.norm_impacts[par.name] = imp_impact


  def impact(self, par : str) -> np.array :
    """Provide the relative variations of the per-bin event yields for a given NP

      Args:
         par       : name of the NP
      Returns:
         per-bin relative variations (shape : nbins)
    """
    if not par in self.impacts and not par in self.norm_impacts :
      return np.zeros(len(self.nominal_yields)) # no registered impact: return [0...0]
    impact_data = self.impacts[par] if par in self.impacts else self.norm_impacts[par]
    if isinstance(impact_data, np.ndarray) : return impact_data
    if isinstance(impact_data, list) : return np.array(impact_data, dtype=float)
    if isinstance(impact_data, (float, int)) : return np.array( [ impact_data ] * len(self.nominal_yields), dtype=float)
    raise ValueError(f"Impact data {repr(impact_data)} is not of expected type.")


  def normalization(self, real_vals : dict) -> float :
    """Compute the overall normalization factor

      Args:
         real_vals : a dictionary of parameter name: value pairs
      Returns:
         normalization factor value
    """
    #print('njpb', self.name, self.norm.value(real_vals), self.nominal_norm)
    return self.norm.value(real_vals)/self.nominal_norm


  def yields(self, real_vals : dict) -> np.ndarray :
    """Compute the scaled yields for a given value of the POIs

      Args:
         real_vals : a dictionary of parameter name: value pairs
      Returns:
         the array of normalized event yields
    """
    return self.normalization(real_vals)*self.nominal_yields


  def gradient(self, pois : dict, reals : dict, real_vals : dict) -> np.array :
    """Compute the gradient of the sample yields. 
    
       Returns the gradient of the per-bin nominal yields
       wrt the POIs. Note that this is uses the *nominal*
       yields, not modified for NP effects.

      Args:
         pars_dict : a dictionary of parameter name: value pairs
      Returns:
         per-bin gradient as a 2D array of size (n_bins, n_pois)
    """
    norm_grad = self.norm.gradient(pois, reals, real_vals)
    if norm_grad is None : return None
    # norm_grad is a 1D array of size n_pois
    # nominal_yields is also 1D, size n_bins
    # nominal_yields[:,None] has size (n_bins, 1), and the '1' can be "broadcast" to match the n_poi dimension of norm_grad
    # noting that broadcasting always works on the last index of the first tensor, so [:, None] is what we want.
    # So we end up with a 2D array of size (n_bins, n_pois)
    return self.nominal_yields[:,None]*norm_grad/self.nominal_norm


  def hessian(self, pois : dict, reals : dict, real_vals : dict) -> np.array :
    """Compute the Hessian of the sample yields

       If `norm_only` is true, only the normalization part is
       returned -- i.e. this is not multiplied into the 
       expected yields. If `relative` is true, then the result
       is divided by the normalization for the same poi values.

      Args:
         pars_dict : a dictionary of parameter name: value pairs
      Returns:
         normalization factor value
    """
    norm_hess = self.norm.hessian(pois, reals, real_vals)
    if norm_hess is None : return None
    return self.nominal_yields[:, None, None]*norm_hess/self.nominal_norm


  def channel_name(self) :
    """Shortcut to the channel name

      Returns:
        The name of the channel this sample is part of
    """
    return self.channel.name if self.channel is not None else ''


  def __str__(self) -> str :
    """Provide a description string

      Returns:
        The object description
    """
    return 'Sample ' + self.string_repr(verbosity = 1)


  def string_repr(self, verbosity : int = 1, pre_indent : str = '', indent : str = '   ') :
    """Return a string representation of the object

      Same as __str__ but with options

      Args:
        verbosity : verbosity of the output
        pre_indent: number of indentation spaces to add to all lines
        indent    : number of indentation spaces to add to fields of this object

      Returns:
        the object description
    """
    rep = self.name
    if verbosity == 1 :
      rep += ', norm = %s (nominal norm = %s), nominal yield = %g' % (str(self.norm), str(self.nominal_norm), np.sum(self.nominal_yields))
    if verbosity >= 2 :
      rep += ', norm = %s (nominal norm = %s), nominal yield : ' % (str(self.norm), str(self.nominal_norm))
      for i, y in enumerate(self.nominal_yields) :
        rep += '\n%s o bin %2d : %g' % (pre_indent, i, y)
    return rep


  def pack_impacts(self, tolerance : float = 1E-2, num_digits : int = 4, zero_tolerance = 1E-5) :
    """Reduce the size of the impacts

      Args:
        tolerance : the allowed difference between elements to declare them identical
        num_digits : the maximum number of digits to output (None to leave numbers as they are)
        zero_tolerance : (absolute) tolerance for == 0
    """
    new_impacts = {}
    for par, impacts in self.impacts.items() :
      packed_impacts = self.pack(impacts, tolerance, num_digits, zero_tolerance)
      if packed_impacts is not None : new_impacts[par] = packed_impacts
    self.impacts = new_impacts


  def pruned_impacts(self, zero_tolerance : float = 1E-7) :
    """Remove entries with 0 impact

      Args:
        zero_tolerance : the maximum absolute value of impacts to declare them to be 0.
    """
    pruned_impacts = {}
    for par, impacts in self.impacts.items() :
      packed_impacts = self.pack(impacts, zero_tolerance, num_digits = None)
      if packed_impacts is None : continue
      if isinstance(packed_impacts, float) and abs(packed_impacts) < zero_tolerance : continue
      pruned_impacts[par] = packed_impacts
    return pruned_impacts


  def load_dict(self, sdict : dict) -> 'Sample' :
    """Load object information from a dictionary of markup data

      Args:
        sdict: A dictionary containing markup data

      Returns:
        self
    """
    self.name = self.load_field('name', sdict, '', str)
    self.norm = Norm.instantiate(sdict)
    self.nominal_norm = self.load_field('nominal_norm', sdict, 1, [float, int])
    self.nominal_yields = self.load_field('nominal_yields', sdict, [1], [np.ndarray, list, float, int])
    if isinstance(self.nominal_yields, (float, int)) :
      self.nominal_yields = np.array([ self.nominal_yields ], dtype=float)
    if isinstance(self.nominal_yields, list) :
      self.nominal_yields = np.array(self.nominal_yields, dtype=float)
    self.impacts = self.load_field('impacts', sdict, {}, dict)
    return self

  def fill_dict(self, sdict : dict) :
    """Save information to a dictionary of markup data

      Args:
         sdict: A dictionary containing markup data
    """
    sdict['name'] = self.name
    # In the 1-bin case, we can absorb the nominal yields in the norm
    if len(self.nominal_yields) == 1 and isinstance(self.norm, FixedNorm) :
      self.norm.val = self.norm.val*self.nominal_yields[0]
      self.nominal_yields[0] = 1
    self.norm.fill_dict(sdict)
    if not (len(self.nominal_yields) == 1 and self.nominal_yields[0] == 1) :
        sdict['nominal_yields'] = self.unnumpy(self.nominal_yields)
    if self.nominal_norm != 1 :
      sdict['nominal_norm'] = self.unnumpy(self.nominal_norm)
    sdict['impacts']       = self.unnumpy(self.pruned_impacts())

