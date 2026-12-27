"""Module containing the core fastprof code

The code is organized around the following classes:

  * :class:`Model` : the class implementing the likelihood model. This has the HistFactory structure, with
    stuctural elements that are defined in the :mod:`fastprof.elements` module :

    * The model two types of parameters:

       * *Parameters of interest* (POIs), implemented as :class:`fastprof.elements.ModelPOI` objects

       * *Nuisance parameters* (NPs), implemented as :class:`fastprof.elements.ModelNP` objects.

    * The model is split into a number of channels, represented by :class:`fastprof.elements.Channel` objects, which each define

       * A number of measurement bins

       * A number of samples, represented by :class:`fastprof.elements.Sample` objects, each defining a
         contribution to the expected bin yields.

  * :class:`Parameters` : a class storing a set of values for model POIs and NPs.

  * :class:`Data` : a class storing the observed data (the observed bin yields for each channel and the auxiliary observables for each NP) together with the corresponding model

  * :class:`ProfileLikelihood` : a class storing the observed data (the observed bin yields for each channel and the auxiliary observables for each NP) together with the model

  All the classes support loading from / saving to markup files. The basic mechanism for this is implemented in the :class:`fastprof.elements.Serializable` base class from which they all derive.
"""

import numpy as np
import math, sys
import matplotlib.pyplot as plt

from .base import Serializable


# -------------------------------------------------------------------------
class ModelAux (Serializable) :
  """Class representing an auxiliary observable of the model

  Stores the information relevant for the auxiliary observables
  that provide a constraint on some model NPs (see attributes).
  Implements markup loading/saving through the :class:`Serializable`
  base class.
  This class represents the aux. obs specification and does not
  store the its value.

  Attributes:
    name          (str)   : the name of the aux. obs.
    min_value     (float) : the lower bound of the allowed range of the parameter
    max_value     (float) : the upper bound of the allowed range of the parameter
    unit          (str)   : the unit in which the parameter is expressed
    description   (str)   : a description string for the object
 """

  def __init__(self, name = '', min_value : float = None, max_value : float = None,
               unit : str = None, description : str = None) :
    """Initialize object attributes

      Missing arguments are set to None.

      Args:
        name          : the name of the parameter
        min_value     : the lower bound of the allowed range of the parameter
        max_value     : the upper bound of the allowed range of the parameter
        unit          : the unit in which the parameter is expressed
        description   : a description string for the object
    """
    self.name = name
    self.description = description
    self.unit = unit
    self.min_value = min_value
    self.max_value = max_value

  def __str__(self) -> str :
    """Return a description string
      Returns:
        the object description
    """
    return 'aux_obs ' + self.string_repr(verbosity = 1)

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
      rep += ' (min = %g%s, max = %g%s)' % (self.good_float(self.min_value), unit, self.good_float(self.max_value), unit)
    elif verbosity >= 2 :
      rep += '\n%smin_value = %5g%s' % (pre_indent + indent, self.good_float(self.min_value), unit)
      rep += '\n%smax_value = %5g%s' % (pre_indent + indent, self.good_float(self.max_value), unit)
      rep += '\n%sdescription = %s' % self.description if self.description is not None else ''
    return rep

  def load_dict(self, sdict) -> 'ModelAux' :
    """Load object information from a dictionary of markup data

      Args:
        sdict: a dictionary containing markup data

      Returns:
        self
    """
    self.name = self.load_field('name', sdict, self.name, str)
    self.description = self.load_field('description', sdict, None, str)
    self.unit = self.load_field('unit', sdict, None, str)
    self.min_value = self.load_field('min_value', sdict, None, [int, float])
    self.max_value = self.load_field('max_value', sdict, None, [int, float])
    return self

  def fill_dict(self, sdict) :
    """Save information to a dictionary of markup data

      Args:
         sdict: a dictionary containing markup data
    """
    sdict['name'] = self.name
    if self.description is not None : sdict['description'] = self.description
    if self.unit is not None : sdict['unit'] = self.unit
    sdict['min_value'] = self.unnumpy(self.min_value)
    sdict['max_value'] = self.unnumpy(self.max_value)


# -------------------------------------------------------------------------
class ModelNP(Serializable) :
  """Class representing a NP of the model

  Stores the information relevant for NPs (see attributes),
  implements markup loading/saving through the :class:`Serializable`
  base class.
  This class represents the NP specification and does not
  store its value, uncertainties, etc.

  NPs have two representations:

  * Their original representation in the full model, with a nominal value
    given by the `nominal_value` attribute and a variations given by the
    `variations` attribute

  * A *scaled* representation in the linearized model (see :class:`Model`),
    where their values represent pulls : the nominal is 0, and 1 represents
    a :math:`1\\sigma` deviation from the nominal

  The scaled representation is obtained from the original as
  `scaled` = (`original` - `nominal_value`)/`variation`.

  Attributes:
    name           (str)   : the name of the parameter
    nominal_value  (float) : the reference value of the parameter used to compute nominal sample yields
    variation      (float) : the uncertainty on the parameter value
    constraint     (float) : the value of the width of the constraint Gaussian,
                             for constrained NPs (otherwise None). The value is
                             in *unscaled* units (same as `nominal_value` and `variation`)
    aux_obs        (:class:`ModelAux`) : pointer to the corresponding aux. obs. object,
                                         for constrained NPs.
    unit           (str)   : the unit in which the parameter is expressed
    description    (str)   : a description string for the object
"""

  def __init__(self, name = '', nominal_value : float = 0, variation : float = 1,
               constraint : float = None, aux_obs : str = None,
               unit : str = None, description : str = None) :
    """Initialize object attributes

      Missing arguments are set to None.

      Args:
        name          : the name of the parameter
        nominal_value : the reference value of the parameter used to compute nominal sample yields
        variation     : the uncertainty on the parameter value
        constraint    : the value of the width of the constraint Gaussian,
                        for constrained NPs (otherwise None). The value is
                        in *unscaled* units (same as `nominal_value` and `variation`)
        aux_obs       : the name of the corresponding aux. obs., for constrained NPs
        unit          : the unit in which the parameter is expressed
        description   : a description string for the object
    """
    self.name = name
    self.description = description
    self.unit = unit
    self.nominal_value = nominal_value
    self.variation = variation
    self.constraint = constraint
    self.aux_obs = aux_obs


  def is_free(self) -> bool :
    """Returns if an NP is free (unconstrained) or constrained by an aux. obs.

      Returns:
         bool: True for a free parameter, False for a constrained one
    """
    return self.constraint is None


  def unscaled_value(self, scaled_value : float) -> float :
    """Returns the unscaled value of a NP, for a given scaled value

      See the class description (:class:`ModelNP`) for an explanation of scaled vs. unscaled.

      Args:
        scaled_value: the scaled value of the NP
      Returns:
        the corresponding unscaled value
    """
    return self.nominal_value + scaled_value*self.variation


  def scaled_value(self, unscaled_value : float) -> float :
    """Returns the scaled value of a NP, for a given unscaled value

      See the class description (:class:`ModelNP`) for an explanation of scaled vs. unscaled.

      Args:
        unscaled_value: the unscaled value of the NP
      Returns:
        the corresponding scaled value
    """
    return (unscaled_value - self.nominal_value)/self.variation


  def unscaled_error(self, scaled_error : float) -> float :
    """Returns the unscaled error of a NP

      See the class description (:class:`ModelNP`) for an explanation of scaled vs. unscaled.

      Args:
        scaled_error: the scaled value of the NP
      Returns:
        the corresponding unscaled error
    """
    return scaled_error*self.variation


  def scaled_error(self, unscaled_error : float) -> float :
    """Returns the scaled error of a NP

      See the class description (:class:`ModelNP`) for an explanation of scaled vs. unscaled.

      Args:
        unscaled_error: the scaled value of the NP
      Returns:
        the corresponding unscaled error
    """
    return unscaled_error/self.variation



  def scaled_constraint(self) -> float :
    """Returns the scaled value of the NP constraint

      See the class description (:class:`ModelNP`) for an explanation of scaled/unscaled.

      Returns:
        the scaled constraint value
    """
    return self.constraint/self.variation


  def generate_aux(self, value : float) -> float :
    """Randomly generate an aux. obs value for this NP

      Constrained NPs represent the mean of a Gaussian of width `constraint`.
      The function generates a random value in this distribution.

      Args:
        value : the unscaled value of the NP
      Returns:
        a random value for the aux. obs.
    """
    if self.constraint is None : return 0
    return np.random.normal(value, self.constraint)


  def __str__(self) -> str :
    """Return a description string

      Returns:
        The object description
    """
    return 'NP ' + self.string_repr(verbosity = 1)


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
    constraint = ' constrained to %s with σ = %g%s' % (self.aux_obs, self.constraint, unit) if self.aux_obs is not None else ' free parameter'
    rep = '%s%s' % (pre_indent,  self.name)
    if verbosity == 1 :
      rep += ' = %g +/- %g%s%s' % (self.nominal_value, self.variation, unit, constraint)
    elif verbosity >= 2 :
      rep += '\n%snominal_value = %g%s' % (pre_indent + indent, self.nominal_value, self.unit)
      rep += '\n%svariation = %g%s' % (pre_indent + indent, self.variation, self.unit)
      rep += '\n%sconstraint = %s' % (pre_indent + indent, constraint)
      rep += '\n%sdescription = %s' % self.description if self.description is not None else ''
    return rep


  def load_dict(self, sdict) :
    """Load object information from a dictionary of markup data

      Args:
        sdict: a dictionary containing markup data

      Returns:
        self
    """
    self.name = self.load_field('name', sdict, self.name, str)
    self.description = self.load_field('description', sdict, None, str)
    self.unit = self.load_field('unit', sdict, None, str)
    self.nominal_value = self.load_field('nominal_value', sdict, 0, [int, float])
    self.variation = self.load_field('variation', sdict, None, [int, float])
    self.constraint = self.load_field('constraint', sdict, None)
    if self.variation is None :
      self.variation = self.constraint if self.constraint is not None else 1
    if self.constraint is not None :
      self.aux_obs = self.load_field('aux_obs', sdict, None, str)
    else :
      self.aux_obs = None
    return self


  def fill_dict(self, sdict) :
    """Save information to a dictionary of markup data

      Args:
         sdict: a dictionary containing markup data
    """
    sdict['name'] = self.name
    if self.description is not None : sdict['description'] = self.description
    if self.unit is not None : sdict['unit'] = self.unit
    sdict['nominal_value'] = self.unnumpy(self.nominal_value)
    sdict['variation']     = self.unnumpy(self.variation)
    if self.constraint is not None : sdict['constraint']    = self.unnumpy(self.constraint)
    if self.aux_obs is not None : sdict['aux_obs'] = self.aux_obs



# -------------------------------------------------------------------------
class Parameters :
  """Class representing a set of parameter values

  Stores one full set of model parameter values, both POI and NP.
  Only the numerical values are stored. The parameter names and properties
  can be accessed through the optional `model` attribute, if it set. However
  these are not required for the basic functionality.
  Storage is in 2 np.arrays, one for POIs and one for NPs.

  NPs are stored in their scaled form (see the description of :class:`fastprof.elements.ModelNP`),
  but the unscaled form can be used as well if `model` is set (as this requires
  knowledge of parameter properties not stored locally).

  Attributes:
     pois (np.array): the POI values
     nps (np.array): the NP values
     model (Model): pointer to a :class:`Model` object containing the full
       model information, including parameter names and properties.
  """

  def __init__(self, poi_values : np.ndarray, np_values : np.ndarray = None, pois : dict = None, nps : dict = None) :
    """Initialize a Parameters object from POI and NP values

      The POIs can be provided in a number of formats:

      * An np.ndarray of POI values, with parameter values provided in the
        same order as they appear in the model.

      * A dict of POI name : value pairs with one entry for each model POI.

      * A single number, for a model with a single POI

      NPs are optional; they can be provided as a single number or a np.ndarray
      as for POIS, and will otherwise default to 0.

      In all cases, the inputs are copied locally.

      Args:
        poi_values : float-array of POI values
        np_values  : float-array of NP values
        pois       : optional {name:obj} dict with obj of type POI
        nps        : optional {name:obj} dict with obj of type ModelNP
    """
    self.poi_values = self.load_values(poi_values, list(pois), 'POI')
    if nps is not None and (np_values is None or len(np_values) == 0) :
      self.np_values = np.zeros(len(nps))
    else :
      self.np_values  = self.load_values(np_values,  list(nps),  'NP')
    self.pois = pois
    self.nps = nps


  def load_values(self, values, pars : list, par_type : str = 'POI') :
    if isinstance(values, np.ndarray) :
      if values.ndim != 1 : raise ValueError(f'Input {par_type}s should be a 1D np.array, got {values}')
      return values
    if isinstance(values, dict) :
      if pars is None : raise ValueError(f'Must provide a list {par_type}s when initializing from a dict')
      array = np.array([ np.nan ]*len(pars), dtype=float)
      for i in range(0, len(pars)) :
        if pars[i] in values : array[i] = values[pars[i]]
      if np.isnan(array).any() :
        raise ValueError(f'Input {par_type} dictionary did not contain a valid numerical value for each {par_type}, got only:\n {chr(10).join(values.keys())}.')
      return np.array(array, dtype=float)
    elif isinstance(values, (float, int)) :
      if pois is not None :
        return np.array([values]*len(pois), dtype=float)
      else :
        return np.array([values], dtype=float)
    elif isinstance(values, list) :
      return np.array(values, dtype=float)


  def clone(self) -> 'Parameters' :
    """Return a clone of a Parameters object

      Performs a deep-copy operation at the required level: deep-copy
      the np.ndarray objects, but shallow-copy the model pointer

      Returns:
        the new clone
    """
    return Parameters(np.array(self.poi_values, dtype=float), np.array(self.np_values, dtype=float), self.pois, self.nps)


  def __str__(self) -> str :
    """Provides a description string

      Returns:
        the object description
    """
    s = ''
    if self.pois is None :
      s += 'POIs = ' + str(self.poi_values) + '\n'
    else :
      max_length = max([ len(par) for par in self.pois ]) if len(self.pois) > 0 else 0
      s += 'POIs : ' + '\n       '.join( [ ('%-' + str(max_length) + 's = %8.4f') % (p.name,v) for p, v in zip(self.pois.values(), self.poi_values) ] ) + '\n'
    if self.nps is None :
      s += 'NPs  = ' + str(self.np_values)  + '\n'
    else :
      max_length = max([ len(par) for par in self.nps ]) if len(self.nps) > 0 else 0
      s += 'NPs  : ' + '\n       '.join( [ ('%-' + str(max_length) + 's = %8.4f (unscaled : %12.4f)') % (p.name,v, self.unscaled(p.name)) for p, v in zip(self.nps.values(), self.np_values ) ] )
    return s


  def __contains__(self, par : str) -> bool :
    """Tests if a parameter is present

      Args:
        par : name of a parameter (either POI or NP)

      Returns:
        True if a parameter of this name is present, False otherwise
    """
    if self.pois is None or self.nps is None : raise ValueError('Cannot perform operation without parameter specifications.')
    return par in self.pois or par in self.nps


  def get(self, par : str, unscaled : bool = False) -> float :
    """Implement [] lookup of POI and NP names

      Returns *scaled* values of the NPs.

      Args:
        par : name of a parameter (either POI or NP)

      Returns:
        the value of the parameter
    """
    if self.pois is None or self.nps is None : raise ValueError('ERROR: cannot perform operation without parameter specifications.')
    if par in self.pois : return self.poi_values[list(self.pois).index(par)]
    if par in self.nps  :
      val = self.np_values [list(self.nps ).index(par)]
      return val if not unscaled else self.nps[par].unscaled_value(val)
    raise KeyError('Model parameter %s not found' % par)


  def __getitem__(self, par : str) -> float :
    """Implement [] lookup of POI and NP names

      Returns *scaled* values of the NPs.

      Args:
        par : name of a parameter (either POI or NP)

      Returns:
        the value of the parameter
    """
    return self.get(par)


  def set_pois(self, pois : np.ndarray) -> 'Parameters' :
    """Set the POI array

      Args:
        pois : array of new POI values
      Returns:
        self
    """
    if pois.shape != self.poi_values.shape : raise ValueError('ERROR: cannot set POI array %s to %s.' % (str(self.poi_values), str(pois)))
    self.poi_values = np.array(pois, dtype=float)
    return self


  def set_nps(self, nps : np.ndarray) -> 'Parameters' :
    """Set the NP array

      Args:
        nps : array of new NP values
      Returns:
        self
    """
    if nps.shape != self.np_values.shape : raise ValueError('Cannot set NP array %s to %s.' % (str(self.np_values), str(nps)))
    self.np_values = np.array(nps, dtype=float)
    return self


  def set(self, par : str, val : float, unscaled : bool = False) -> 'Parameters' :
    """Set the value of a parameter (POI or NP)

      Args:
        par : name of a parameter (either POI or NP)
        val : parameter value to set
        unscaled : for NPs, interpret `val` as a *scaled* (False) or *unscaled* (True) value,
                   see the description of :class:`fastprof.elements.ModelNP` for details
      Returns:
        self
    """
    if self.pois is None or self.nps is None : raise ValueError('Cannot perform operation without parameter specifications.')
    if par in self.pois :
      self.poi_values[list(self.pois).index(par)] = val
      return self
    if par in self.nps :
      self.np_values[list(self.nps).index(par)] = val if not unscaled else self.nps[par].scaled_value(val)
      return self
    raise KeyError('Model parameter %s not found' % par)


  def __setitem__(self, par : str, val : float) -> 'Parameters' :
    """Implement setting parameters using pars['parname'] = 3.14 syntax, for both POIs and NPs

      For NPs, `val` is considered to be a *scaled* value (use :meth:`Parameters.set` to
      set *unscaled* values.

      Args:
        par : name of a parameter (either POI or NP)
        val : parameter value to set
      Returns:
        self
    """
    return self.set(par, val)


  def unscaled(self, par : str) -> float :
    """Returns the unscaled value of an NP

      Args:
        par : an NP name

      Returns:
        the unscaled value of the NP
    """
    if self.nps is None : raise ValueError('ERROR: cannot perform operation without NP specifications.')
    if par not in self.nps : raise KeyError('ERROR: nuisance parameter %s not found' % par)
    return self.get(par, unscaled = True)


  def dict(self, nominal_nps : bool = False, unscaled_nps : bool = True, pois_only : bool = False) -> dict :
    """Returns a dictionary of parameter name : value pairs

      Args:
        nominal_nps : set NPs to their nominal values
        unscaled_nps : specifies whether to use the *unscaled* (True) or *scaled* (False)
                      value for NPs.
        pois_only : only include POIs

      Returns:
        Dictionary of parameter name : value pairs
    """
    if self.pois is None or self.nps is None : raise ValueError('ERROR: cannot perform operation without parameter specifications.')
    if nominal_nps : return Parameters(self.poi_values, pois = self.pois, nps = self.nps).dict(nominal_nps=False, unscaled_nps=unscaled_nps)
    dic = { poi : val for poi, val in zip(self.pois.keys(), self.poi_values) }
    if pois_only : return dic
    for par in self.nps : dic[par] = self.unscaled(par) if unscaled_nps else self[par]
    return dic

  def partial_dict(self, par_names : list, nominal_nps : bool = False, unscaled_nps : bool = True) :
    if self.pois is None or self.nps is None : raise ValueError('ERROR: cannot perform operation without parameter specifications.')
    dic = { par_name : self.get(par_name, unscaled = unscaled_nps) for par_name in par_names}
    return dic


  def set_from_dict(self, dic : dict, unscaled_nps : bool = False) -> 'Parameters' :
    """Set parameter values form a dictionary of parameter name : value pairs

      Args:
        dic : a dictionary containing parameter name : value pairs
        unscaled_nps : specifies whether NP values in `dic` should be
          considered as *unscaled* (raw values) or *scaled* (pull values).

      Returns:
        self
    """
    if self.pois is None or self.nps is None : raise ValueError('ERROR: cannot perform operation without a model.')
    for par in self.pois :
      if par in dic : self.set(par, dic[par])
    for par in self.nps :
      if par in dic : self.set(par, dic[par], unscaled = unscaled_nps)
    return self

