"""Module containing the building blocks for fastprof models:

  * :class:`POI`, representing model *parameters of interest* (POIs).

  * :class:`ModelNP`, representing model *nuisance parameters* (NPs)

  * :class:`ModelAux`, representing an *auxiliary observable* (aux. obs.) of the model

  All the classes support loading from / saving to markup files. The basic mechanism for this I/O is implemented in the :class:`Serializable` base class from which they all derive. The JSON and YAML markup formats are supported.
"""

import copy
import numpy as np
import json, yaml
from abc import abstractmethod
from inspect import signature

# -------------------------------------------------------------------------
class Serializable :
  """An abstract base class for objects that load from / save to a markup filename

  The class implements

  * load() and save() methods with filename arguments,

  * load_json() and save_json() with markup object arguments.

  Both sets are implemented in terms of the abstract methods load_dict() and
  fill_dict(), which operate on dictionaries and should be implemented
  in the derived classes.
  """

  def __init__(self) :
    pass


  def load(self, filename : str, flavor : str = None) -> 'Serializable' :
    """Load the object from a markup file

      Args:
        filename: name of the file to load from
        flavor  : input markup flavor (currently supported: 'json' [default], 'yaml')
      Returns:
        Serializable: self
    """
    if flavor is None : flavor = self.guess_flavor(filename, 'json')
    with open(filename, 'r') as fd :
      if flavor == 'json' :
        sdict = json.load(fd)
      elif flavor == 'yaml' :
        sdict = yaml.safe_load(fd)
      else :
        raise KeyError("Unknown markup flavor '%s',  so far only 'json' or 'yaml' are supported" % flavor)
    return self.load_dict(sdict)


  def save(self, filename, flavor : str = None, payload : dict = None) -> 'Serializable' :
    """Save the object to a markup file

      Args:
        filename: name of the file to save to
        flavor  : input markup flavor (currently supported: 'json' [default], 'yaml')
        payload : the data that should be saved

      Returns:
        Serializable: self
    """
    if flavor is None : flavor = self.guess_flavor(filename, 'json')
    sdict = self.dump_dict() if payload is None else payload
    with open(filename, 'w') as fd :
      if flavor == 'json' : return json.dump(sdict, fd, ensure_ascii=True, indent=3)
      if flavor == 'yaml' : return yaml.dump(sdict, fd, sort_keys=False, default_flow_style=None, width=10000)
      raise KeyError("Unknown markup flavor '%s',  so far only 'json' or 'yaml' are supported" % flavor)


  def guess_flavor(self, filename, default) -> str :
    """Save the object to a markup file

      Args:
        filename: name of the file to load from
        default : return value if the guessing is unsuccessful

      Returns:
        str: the markup flavor (currently 'json' or 'yaml')
    """
    if filename[-4:] == 'json' : return 'json'
    if filename[-4:] == 'yaml' : return 'yaml'
    return default


  def load_markup(self, data : str, flavor : str = 'json') -> 'Serializable' :
    """Load the object from a markup string

      Args:
        data  : markup data to load, in string format
        flavor: input markup flavor (currently supported: 'json' [default], 'yaml')

      Returns:
        Serializable: self
    """
    if flavor == 'json' :
      sdict = json.loads(data)
    elif flavor == 'yaml' :
      sdict = yaml.load(data)
    else :
      raise KeyError("Unknown markup flavor '%s',  so far only 'json' or 'yaml' are supported" % flavor)
    return self.load_dict(sdict)


  def dump_markup(self, flavor : str = 'json') -> str :
    """Dumps the object as a markup string

      Args:
        flavor: input markup flavor (currently supported: 'json' [default], 'yaml')

      Returns:
        str: the markup string encoding the object contents
    """
    sdict = self.dump_dict(sdict)
    if flavor == 'json' : return json.dumps(sdict, ensure_ascii=True, indent=3)
    if flavor == 'yaml' : return yaml.dump(sdict, sort_keys=False, default_flow_style=None, width=10000)
    raise KeyError("Unknown markup flavor '%s',  so far only 'json' or 'yaml' are supported" % flavor)


  def dump_dict(self) -> dict :
    """Dumps the object as a dictionary of markup data

      Returns:
        dict: dictionary with the object contents
    """
    sdict = {}
    self.fill_dict(sdict)
    return sdict


  @classmethod
  def load_field(cls, key : str, dic : dict, default = None, types : list = []) :
    """Load information from a dictionary of markup data, using a provided key

      If the key is not present, or if the value type is not among the
      ones listed in `types`, then `default` is returned instead.

      Args:
         key    : key to look up in the dictionary
         dic    : dictionary object in which to look up the key
         default: default value to return if `key` is absent in `dic`, or the return type is not listed (default: None)
         types  : list of strings giving allowed return types (default: [], allows all types)

      Returns:
        (depends): the value indexed by `key` in `dic`, or `default` if not present or not of the expected type.
    """
    if not key in dic : return default
    val = dic[key]
    if val is None : return val
    if not isinstance(types, list) : types = [ types ]
    if types == [ np.ndarray ] : types.append(list)
    if types != [] and not any([isinstance(val, t) for t in types]) :
      raise TypeError('Object at key %s in markup dictionary has type %s, not the expected %s' %
                      (key, val.__class__.__name__, '|'.join([t.__name__ for t in types])))
    if types == [ np.ndarray, list ] : val = np.array(val, dtype=float)
    return val


  @staticmethod
  def unnumpy(obj : np.ndarray) -> list :
    """Process numpy data to make it serializable

      numpy objects such as np.ndarray cannot be serialized to markup
      as-is and need tobe converted (e.g. arrays to lists). This function
      performs this conversion recursively on arrays and dicts containing
      arrays.

      Args:
         obj : object to convert

      Returns:
        (depends): the same object in serializable form
    """
    if isinstance(obj, np.int64) : return int(obj)
    if isinstance(obj, np.float64) : return float(obj)
    if isinstance(obj, np.ndarray) or isinstance(obj, list) :
      if len(obj) == 1 :
        return Serializable.unnumpy(obj[0])
      else :
        return [ Serializable.unnumpy(element) for element in obj ]
    if isinstance(obj, dict) :
      return { key : Serializable.unnumpy(value) for key, value in obj.items() }
    return obj


  @staticmethod
  def good_float(value : float) -> float :
    """Replace `None` values by a `NaN` to make it serializable

      Args:
         value : object to convert

      Returns:
        float: the same object in serializable form
    """
    return value if value is not None else float('nan')


  @staticmethod
  def trim_float(x : float, num_digits : int = 7) -> float :
    """Trim a floating-point number to a given number of digits

      Args:
         x : the value to operate on
         num_digits : the maximum number of digits to output (None to leave numbers as they are)

      Returns:
        A float with the extra digits removed
    """
    if num_digits is None : return x
    return float(np.format_float_scientific(x, num_digits, trim='-'))


  @staticmethod
  def trim_list(data : list, num_digits : int = 7) -> float :
    """Trim a floating-point number to a given number of digits

      Args:
         data : the list to operate on
         num_digits : the maximum number of digits to output (None to leave numbers as they are)

      Returns:
        A list with the extra digits removed
    """
    if num_digits is None : return data
    return np.array([ Serializable.trim_float(x) for x in data ], dtype=float)


  @staticmethod
  def pack(data : list, tolerance : float = 1E-2, num_digits : int = 7, zero_tolerance = 1E-5) -> np.ndarray :
    """Check if a list has elements that are all the same (within tolerance)

      Args:
        data : the input data
        tolerance : the allowed relative difference between elements to declare them identical
        num_digits : the maximum number of digits to output (None to leave numbers as they are)
        zero_tolerance : (absolute) tolerance for == 0

      Returns:
        None if all the elements are identical and within zero_tolerance of 0.
        If all elements are equal but not zero, a single float giving their common value
        Otherwise a copy of the input data.
    """
    if isinstance(data, (int, float)) :
      new_data = Serializable.trim_float(data, num_digits)
      return new_data if abs(new_data) > abs(zero_tolerance) else None
    if len(data) == 0 : return []
    pack_ok = True
    average = sum(data)/len(data)
    new_data = []
    for value in data :
      if abs(value - average) > abs(tolerance*average) and abs(value - average) > abs(zero_tolerance) :
        pack_ok = False
      new_data.append(Serializable.trim_float(value, num_digits))
    if pack_ok :
      if num_digits is not None :
        average = Serializable.trim_float(average, num_digits)
        return average if abs(average) > abs(zero_tolerance) else None
    return new_data


  @abstractmethod
  def load_dict(self, sdict: dict) -> 'Serializable' :
    """Abstract method to load information from a dictionary of markup data

      Args:
        sdict: a dictionary containing markup data

      Returns:
        self
    """
    return self

  @abstractmethod
  def fill_dict(self, sdict) :
    """Abstract method to save information to a dictionary of markup data

      Args:
         sdict: a dictionary containing markup data
    """
    pass



# -------------------------------------------------------------------------
class POIValues(Serializable) :
  """Class describing an hypothesis on some or all of the likelihood POIs

  Attributes:
    pois (dict)  : the hypothesis parameter values, in { name: value } format
  """

  def __init__(self, hypo : dict = {}) :
    """Initialize the `POIValues` object

    Args:
      hypo : the hypothesis parameters, in { name: value } format
    """
    super().__init__()
    self.pois = { par : val for par, val in hypo.items() } if hypo is not None else {}

  def __contains__(self, par : str) -> bool :
    """Tests if a parameter is present

      Args:
        par : name of a parameter (either POI or NP)

      Returns:
        True if a parameter of this name is present, False otherwise
    """
    return par in self.pois

  def __getitem__(self, par : str) -> float :
    """Implement [] lookup of POI and NP names

      Args:
        par : name of a parameter (either POI or NP)

      Returns:
        The value of the parameter
    """
    return self.pois[par]

  def __setitem__(self, par : str, value : float) :
    """Implement [] lookup of POI and NP names

      Args:
        par : name of a parameter (either POI or NP)
        value : the value to set
    """
    self.pois[par] = value

  def __eq__(self, other : 'POIValues') :
    if isinstance(other, POIValues) : return self.pois == other.pois
    if isinstance(other, dict) : return self.pois == other
    return False


  def __hash__(self) :
    return hash(tuple(self.pois))

  def keys(self)   : return self.pois.keys()
  def values(self) : return self.pois.values()
  def items(self)  : return self.pois.items()

  def load_dict(self, sdict : dict) -> 'POIValues' :
    """Loads the object data

    Args:
      sdict : a dictionary of markup data from which to load the object information
    Returns:
      self
    """
    for par_name, par_value in sdict.items() : self.pois[par_name] = float(par_value)
    return self

  def fill_dict(self, sdict : dict) :
    """Saves the object data

    Args:
      sdict : a dictionary of markup data in which to store the object information
    """
    for par_name, par_value in self.pois.items() : sdict[par_name] = par_value

  def __str__(self) -> str :
    """A description string

    Returns:
      A description string for the object
    """
    return '\n'.join([ '%s = %g' % (par_name, par_value) for par_name, par_value in self.pois.items() ])
