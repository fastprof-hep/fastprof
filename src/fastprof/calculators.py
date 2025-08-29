"""
Classes implementing the computation of test statistics.

  The classes are

  * :class:`TestStatisticCalculator` : perform
    test statistic and p-value computations using
    :class:`PLRData` storage. Derived classes are
    defined for the main test statistics (for now,
    :class:`test_statistics.QMu` and
    :class:`test_statistics.QMuTilda`.

"""

from abc import abstractmethod
from timeit import default_timer as timer
from itertools import chain

from .likelihood import Likelihood, POI
from .fit_data import POIValues, ParValue, LLHValue, LikelihoodRatio, Raster
from .minimizers import POIMinimizer, OptiMinimizer
from .test_statistics import TMu, QMu, QMuTilda


class TestStatisticCalculator :
  """Base class for test statistic computations

  Base class for classes implementing the computation
  of various test statistics. This includes

  * computing the `tmu` test statistic from a linear
     model (included in the minimizer) and a dataset

  * computing other test statistics from PLR data obtained
    either from the previous step, or externally,
    e.g. using :mod:`fit_ws.py`

  * Filling p-value information in PLR data
    objects based on the test statistic
    information.

  Each step operates on a :class:`PLRData` object,
  which is either created or filled with more data.

  The test statistics themselves are defined in the
  :mod:`test_statistics.py` module. Each type
  corresponds to a separate class derived from
  :class:`TestStatisticCalculator`.

  Attributes:
    minimizer (POIMinimizer) : a minimizer object
      (see :mod:`minimizers.py`).
    verbosity : the levelf of verbosity of the output (0 or 1 currently)
  """

  def __init__(self, minimizer : POIMinimizer, verbosity : int = None) :
    """Initialize the `TestStatisticCalculator` object

    Args:
      minimizer : a minimizer algorithm.
    """
    self.minimizer = minimizer
    self.llh = minimizer.llh
    self.verbosity = verbosity if verbosity is not None else minimizer.verbosity

  @classmethod
  def pois(cls, lr : LikelihoodRatio) -> str  :
    """Return the name of the POIs in PLR data

    Note that for now only the single-POI case is
    supported.

    Args:
      lr : an object storing PLR information
    Returns:
      the POI name
    """
    return list(lr.pois)

  @classmethod
  def poi(cls, lr : LikelihoodRatio, index : int = 0) -> str  :
    """Return the name of the POI in PLR data

    Note that for now only the single-POI case is
    supported.

    Args:
      lr : an object storing LR information
    Returns:
      the POI name
    """
    pois = cls.pois(lr)
    if index >= len(pois) : raise KeyError('Cannot access POI with index %d, only %d are defined' % (index, len(pois)))
    return pois[index]

  @abstractmethod
  def fill_pv(self, lr : LikelihoodRatio, bands : int = None) :
    """Fills p-value information from PLR data

    Abstract method to be reimplemented in derived classes
    corresponding to a specific test statistic.

    Args:
      lr : an object storing PLR information
      bands : if not None, produce -bands...+bands error bands
    """
    pass

  def compute_tmu(self, hypo : POIValues, do_free_fit : bool = True, name : str = '') :
    lr = LikelihoodRatio(name, hypo, llh=self.llh)
    hypo_minimizer = self.minimizer.clone()
    hypo_minimizer.set_pois(init_pois=hypo.pois, bounds=self.minimizer.bounds.values(), hypo=hypo.pois, fix_hypo=True)
    # Hypo fit
    if hypo_minimizer.minimize() is None : return None
    lr.hypo_llh = LLHValue('hypo', hypo_minimizer.min_nll, hypo_minimizer.min_pois, llh=self.llh)
      # Free fit
    if do_free_fit is True :
      self.minimizer.set_pois(init_pois=hypo.pois, bounds=self.minimizer.bounds.values(), hypo=hypo.pois, fix_hypo=False)
      if self.minimizer.minimize() is None : return None
      lr.free_llh = LLHValue('free', self.minimizer.min_nll, self.minimizer.min_pois, llh=self.llh)
      lr.update()
    return lr


  def compute_fast_plr(self, hypo : POIValues, name : str = 'fast') -> LikelihoodRatio :
    """Compute `tmu` from a dataset

    The computation is performed in the linear approximation
    using `self.minimizer` (which contains the model
    information) on the provided dataset, at the specified
    hypothesis value.
    A class:`PLRData` object is created with the computed
    PLR information, and this is then used to compute
    the `tmu` value.

    Args:
      hypo : the hypothesis for which to compute the PLR
      name : name of the output :class:`PLRData` object
    Returns:
      an object containing the PLR information
    """
    return self.compute_tmu(hypo, name=name)


  def compute_fast_q(self, hypo : POIValues, name : str = 'fast') -> LikelihoodRatio :
    """Compute `tmu` and the associated p-value from a dataset

    Computes `tmu` using the :meth:`compute_fast_plr`
    method above, and adds the Asimov dataset values and
    the p-value computation from :meth:`fill_pv`.

    Args:
      hypo : the hypothesis for which to compute the PLR
      name : name of the output :class:`PLRData` object
    Returns:
      an object containing the PLR information
    """
    poi_hypo = POIValues(hypo) if isinstance(hypo, dict) else hypo
    if self.verbosity >= 2 : print('Computing data PLR')
    fast_lr = self.compute_fast_plr(poi_hypo, name)
    if self.verbosity >= 2 : print('Generating Asimov')
    asimov_llh = self.llh.asimov()
    if self.verbosity >= 2 : print('Computing Asimov PLR')
    asimov_lr = self.clione(asimov_llh).compute_fast_plr(poi_hypo, name = 'fast_asimov')
    fast_lr.set_asimov(asimov_lr)
    self.fill_pv(fast_lr)
    return fast_lr


  def fill_all_pv(self, raster : Raster, bands : int = None) :
    """Compute p-values in a raster containing PLR values

    Takes as input a raster object containing PLR values at each
    hypothesis point and compute the associated p-values

    Args:
      raster : a raster object
      bands : if not None, produce -bands...+bands error bands
    Returns:
      self
    """
    for lr in raster.lrs.values() : self.fill_pv(lr, bands)


  def compute_fast_results(self, hypos : list, llh : Likelihood, name : str = 'fast', bands : int = None) -> Raster :
    """Compute fast PLR and p-values for a set of hypotheses

    Builds a raster object with the same hypothesis points as the one
    provided in input, containing PLR data and p-values computing
    using a linear model.

    Args:
      hypos  : a list of POIValues objects (or just POI dicts)
      data   : the input dataset
      name   : name of the output :class:`PLRData` objects
      bands : if not None, produce -bands...+bands error bands
    Returns:
      a raster object containing the fast PLR and p-value results
    """
    fast_lr = {}
    start_time = timer()
    for i, hypo in enumerate(hypos) :
      if isinstance(hypo, dict) : hypo = POIValues(hypo)
      if self.verbosity >= 1 :
        print('Processing hypothesis point %d of %d : %s %s' % (i+1, len(hypos), str(hypo), ('[so far %g s/point]' % ((timer() - start_time)/i)) if i > 0 else ''))
      fast_lr[hypo] = self.compute_fast_q(hypo, data, '%s_%g' % (name, i))
    fast = Raster(name, fast_lr, model=data.model)
    self.fill_all_pv(fast, bands)
    return fast


  def recompute_raster(self, raster : Raster, llh : Likelihood, name : str = 'fast', bands : int = None) -> Raster :
    """Compute fast PLR and p-values for a set of hypotheses

    Builds a raster object with the same hypothesis points as the one
    provided in input, containing PLR data and p-values computing
    using a linear model.

    Args:
      raster : a raster object
      data   : the input dataset
      name   : name of the output :class:`LikelihoodRatio` objects
      bands : if not None, produce -bands...+bands error bands
    Returns:
      a raster object containing the fast PLR and p-value results
    """
    return self.compute_fast_results(raster.lr.keys(), data, name, bands)



class TMuCalculator(TestStatisticCalculator) :
  """Calculator class for :math:`t_{\\mu}`

  Implements test statistic and p-value
  computations in :class:`LikelihoodRatio` objects for
  the :math:`t_{\\mu}` test statistic defined in
  the :mod:`test_statistics.py` module.
  """

  def __init__(self, minimizer : POIMinimizer, verbosity : int = None) :
    """Initialize the `TMuCalculator` object

    Args:
      minimizer : a minimizer algorithm.
    """
    super().__init__(minimizer, verbosity)

  def clone(self, new_llh : Likelihood = None) :
    """Clone the calculator

    If a `new_llh` argument is provided, replace
    the likelihood with the new version.

    Args:
      new_llh: a likelihood object
    """
    return TMuCalculator(self.minimizer.clone(new_llh), self.verbosity)


  @classmethod
  def make_q(cls, lr : LikelihoodRatio) -> TMu :
    """Builds a :class:`QMu` test statistic object from PLR data

    Args:
      cls : the TMuCalculator class object (classmethod input)
      lr : an object containing PLR information
    Returns:
      the test statistic
    """
    return TMu([ lr.hypo[poi] for poi in cls.pois(lr) ], tmu=lr.test_statistics['tmu'])


  def fill_pv(self, lr : LikelihoodRatio, bands : int = None) -> 'TMuCalculator' :
    """Fills p-value information from PLR data

    Builds a :class:`TMu` test statistic from the :class:`LikelihoodRatio`
    object provided as input, computes the associated test statistic
    value and p-value, and stores these in the :class:`LikelihoodRatio`
    object.

    Args:
      lr : an object storing PLR information
      bands : if not None, produce -bands...+bands error bands
    Returns:
      self
    """
    try :
      q = self.make_q(lr)
      lr.pvs['pv' ] = q.asymptotic_pv()
      if bands is not None :
        for b in chain(range(bands, 0, -1), range(-1, -bands - 1, -1)) :
          lr.pvs['pv_%+d' % b] = q.asymptotic_pv(variation=b)
    except Exception as inst:
      print("t_mu computation failed for PLR '%s', hypothesis %s, with exception below:" % (lr.name, lr.hypo))
      raise(inst)
    return self


  def compute_fast_results(self, hypos : list, name : str = 'fast', free_fit : str = 'all',
                           bands : int = None) -> Raster :
    """Compute fast PLR and p-values for a set of hypotheses

    Reimplements the general method since it can be done more simply for t_mu
    
    Args:
      raster    : a raster object
      data      : the input dataset
      name      : name of the output :class:`PLRData` objects
      free_fit  : can be 'all' (default, same as general method), 'single' (do a single
                  fit near the best fixed fit) of 'best_fixed_fit' (just take the best fixed fit) 
      bands : if not None, produce -bands...+bands error bands
    Returns:
      a raster object containing the fast PLR and p-value results
    """
    if free_fit not in [ 'all', 'single', 'best_fixed_fit' ] :
      raise ValueError("'free_fit' argument to compute_fast_results should be one of 'all', 'single', 'best_fixed_fit', got '%s'" % free_fit)
    fast_lr = {}
    fixed_pars = {}
    start_time = timer()
    for i, hypo in enumerate(hypos) :
      if self.verbosity >= 1 :
        print('Processing hypothesis point %d of %d : %s %s' % (i+1, len(hypos), str(hypo), ('[so far %g s/point]' % ((timer() - start_time)/i)) if i > 0 else ''))
      lr = self.compute_tmu(hypo, do_free_fit = (free_fit == 'all'), name = f'{name}_{i}')
      fixed_pars[hypo] = lr.hypo_llh.pars
      fast_lr[hypo] = lr
    stop_time = timer()
    if self.verbosity >= 1 : print('Processed %d hypothesis points in %g s (%g s/point)' % (len(hypos), (stop_time - start_time), (stop_time - start_time)/len(hypos)))
    if free_fit == 'single' or free_fit == 'best_fixed_fit' :
      best_fixed = min(fast_lr.items(), key=lambda lr : lr[1].hypo_llh.nll)
      if free_fit == 'best_fixed_fit' :
        common_free_fit = LLHValue('free', best_fixed[1].hypo_llh.nll, fixed_pars[best_fixed[0]], llh=self.llh)
      else : # 'single' case
        start_time = timer()
        if self.verbosity >= 1 : print('Performing global free-POI fit at hypothesis %s' % best_fixed[0])
        self.minimizer.set_pois(bounds=self.minimizer.bounds.values(), hypo=best_fixed[0])
        if self.minimizer.minimize() is None : return None
        if self.verbosity >= 1 : print('Performed free-POI fit in %g s' % (timer() - start_time))
        common_free_fit = LLHValue('free', self.minimizer.min_nll, self.minimizer.min_pois, llh=self.llh)
      for hypo in hypos :
        fast_lr[hypo].free_llh = common_free_fit
        fast_lr[hypo].update() # performs `tmu` computation
    fast = Raster(name, fast_lr, llh=self.llh)
    self.fill_all_pv(fast, bands)
    return fast


class QMuCalculator(TestStatisticCalculator) :
  """Calculator class for :math:`q_{\\mu}`

  Implements test statistic and p-value
  computations in :class:`LikelihoodRatio` objects for
  the :math:`q_{\\mu}` test statistic defined in
  the :mod:`test_statistics.py` module.
  """

  def __init__(self, minimizer : POIMinimizer, verbosity : int = None) :
    """Initialize the `QMuCalculator` object

    Args:
      minimizer : a minimizer algorithm.
    """
    super().__init__(minimizer, verbosity)


  def clone(self, new_llh : Likelihood = None) :
    """Clone the calculator

    If a `new_llh` argument is provided, replace
    the likelihood with the new version.

    Args:
      new_llh: a likelihood object
    """
    return QMuCalculator(self.minimizer.clone(new_llh), self.verbosity)


  @classmethod
  def make_q(cls, lr : LikelihoodRatio) -> QMu :
    """Builds a :class:`QMu` test statistic object from PLR data

    Args:
      cls : the QMuCalculator class object (classmethod input)
      lr : an object containing PLR information
    Returns:
      the test statistic
    """
    return QMu(test_poi = lr.hypo[cls.poi(lr)], tmu = lr.test_statistics['tmu'],
               best_poi = lr.free_fit.fitpars[cls.poi(lr)].value, tmu_Amu = lr.test_statistics['tmu_A0'])

  def fill_pv(self, lr : LikelihoodRatio, bands : int = None) -> 'QMuCalculator' :
    """Fills p-value information from PLR data

    Builds a :class:`QMu` test statistic from the :class:`LikelihoodRatio`
    object provided as input, computes the associated test statistic
    value and p-value, and stores these in the :class:`LikelihoodRatio`
    object.

    Args:
      lr : an object storing PLR information
      bands : if not None, produce -bands...+bands error bands
    Returns:
      self
    """
    try :
      # since we use tmu_Amu to compute CLb, we need tmu_Amu = tmu_A0 (computed from an Asimov with mu'=0)
      q = self.make_q(lr)
      lr.test_statistics['q_mu'] = q.value()
      lr.pvs['pv' ] = q.asymptotic_pv()
      lr.pvs['cls'] = q.asymptotic_cls()
      lr.pvs['clb'] = q.asymptotic_clb()
      if bands is not None :
        for b in chain(range(bands, 0, -1), range(-1, -bands - 1, -1)) :
          lr.pvs['pv_%+d' % b] = q.asymptotic_pv(variation=b)
    except Exception as inst:
      print("q_mu computation failed for PLR '%s', hypothesis %s, with exception below:" % (lr.name, lr.hypo))
      raise(inst)
    return self


class QMuTildaCalculator(TestStatisticCalculator) :
  """Calculator class for :math:`\tilde{q}_{\\mu}`

  Implements test statistic and p-value
  computations in :class:`PLRData` objects for
  the :math:`\tilde)q}_{\\mu}` test statistic defined
  in the :mod:`test_statistics.py` module.
  """
  def __init__(self, minimizer, verbosity : int = None) :
    """Initialize the `QMuTildaCalculator` object

    Args:
      minimizer : a minimizer algorithm.
    """
    super().__init__(minimizer, verbosity)
    self.qs = []


  def clone(self, new_llh : Likelihood = None) :
    """Clone the calculator

    If a `new_llh` argument is provided, replace
    the likelihood with the new version.

    Args:
      new_llh: a likelihood object
    """
    return TMuCalculator(self.minimizer.clone(new_llh), self.verbosity)


  @classmethod
  def make_q(cls, lr) :
    """Builds a :class:`QMuTilda` test statistic object from PLR data

    Args:
      cls : the QMuTildaCalculator class object (classmethod input)
      lr : an object containing PLR information
    Returns:
      the test statistic
    """
    return QMuTilda(test_poi = lr.hypo[cls.poi(lr)], tmu = lr.test_statistics['tmu'],
                    best_poi = lr.free_fit.fitpars[cls.poi(lr)].value, tmu_Amu = lr.test_statistics['tmu_A0'],
                    tmu_A0 = lr.test_statistics['tmu_A0'])

  def fill_pv(self, lr, bands : int = None) :
    """Fills p-value information from PLR data

    Builds a :class:`QMuTilda` test statistic from the :class:`PLRData`
    object provided as input, computes the associated test statistic
    value and p-value, and stores these in the :class:`PLRData`
    object.

    Args:
      lr : an object storing PLR information
      bands : if not None, produce -bands...+bands error bands
    Returns:
      self
    """
    try :
      # since we use tmu_Amu to compute CLb, we need tmu_Amu = tmu_A0 (computed from an Asimov with mu'=0)
      q = self.make_q(lr)
      lr.test_statistics['q~mu'] = q.value()
      lr.pvs['pv' ] = q.asymptotic_pv()
      lr.pvs['cls'] = q.asymptotic_cls()
      lr.pvs['clb'] = q.asymptotic_clb()
      if bands is not None :
        for b in chain(range(bands, 0, -1), range(-1, -bands - 1, -1)) :
          lr.pvs['pv_%+d' % b] = q.asymptotic_pv(variation=b)
          lr.pvs['cls_%+d' % b] = q.asymptotic_cls(variation=b)
    except Exception as inst:
      print("q~mu computation failed for computation '%s', hypothesis %s, with exception below:" % (lr.name, lr.hypo))
      raise(inst)
    return self
