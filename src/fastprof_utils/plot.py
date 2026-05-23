#! /usr/bin/env python

__doc__ = """
*Plot linear model predictions and datasets*

The expected event yields for the model specified by `--model-file` in
channel `--channel` are shown in a histogram plot.

If a dataset is specified, its bin contents are also shown as a bar graph.
The dataset can be either observed data, using the `--data-file` option, or
an Asimov dataset using the `--asimov` option.

The POI values for which to report the model are specified by the `--poi` option.
If POIs are provided along with the `--profile` option, then NPs will be profiled
to the POI value.
If no POIs are provided but a dataset is, then the best-fit POIs for this dataset
are used.
"""
__author__ = "Nicolas Berger <Nicolas.Berger@cern.ch"

from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
from fastprof import Model, Data, Parameters, OptiMinimizer
from fastprof_utils import make_llh, set_vals
import matplotlib.pyplot as plt
from copy import copy
import math
import os, re

####################################################################################################################################
###
def make_parser() :
  parser = ArgumentParser("plot.py", formatter_class=ArgumentDefaultsHelpFormatter)
  parser.description = __doc__
  parser.add_argument("-m", "--model-file"  , type=str  , required=True , help="Name of markup file defining model")
  parser.add_argument("-c", "--channel"     , type=str  , default=None  , help="Name of selected channel(s) (default: first one in the model)")
  parser.add_argument("-i", "--plot-alone"  , type=str  , default=None  , help="Name of samples to plot by itself in a second (dashed) model line")
  parser.add_argument("-e", "--plot-without", type=str  , default=None  , help="Name of samples to exclude in a second (dashed) model line")
  parser.add_argument("-p", "--setval"      , type=str  , default=None  , help="Parameter values, in the form par1=val1,par2=val2,...")
  parser.add_argument("-d", "--data-file"   , type=str  , default=None  , help="Name of markup file defining the dataset (optional, otherwise taken from model file)")
  parser.add_argument("-a", "--asimov"      , type=str  , default=None  , help="Use an Asimov dataset for the specified POI values (format: 'poi1=xx,poi2=yy'")
  parser.add_argument("-x", "--x-range"     , type=str  , default=None  , help="X-axis range, in the form min,max")
  parser.add_argument("-y", "--y-range"     , type=str  , default=None  , help="Y-axis range, in the form min,max")
  parser.add_argument("-l", "--log-scale"   , action='store_true'       , help="Use log scale for plotting")
  parser.add_argument("-b", "--bin-width"   , type=float, default=None  , help="Bin width to use for y-scale normalization")
  parser.add_argument(      "--index-bins"  , action='store_true'       , help="Plot bin index on x-axis instead of bin position")
  parser.add_argument("-s", "--samples"     , type=str  , default=None  , help="Separate out selected samples in a stack (format: [channel:]sample,...)")
  parser.add_argument(      "--profile"     , action='store_true'       , help="Perform a conditional fit for the provided POI value before plotting")
  parser.add_argument(      "--legend"      , type=str, default='upper center', help="Legend location, or None for no legend.")
  parser.add_argument(      "--variations"  , type=str  , default=None  , help="Plot variations with parameters, as par1=val1[:color],par2=val2[:color]...")
  parser.add_argument("-r", "--residuals"   , type=str  , default=None  , help="Show data - model residuals in an inset plot")
  parser.add_argument("-o", "--output-file" , type=str  , default=None  , help="Output file name")
  parser.add_argument("-w", "--window"      , type=str  , default="8x8" , help="Window size (format: (width)x(height) )")
  parser.add_argument(      "--dpi"         , type=int  , default="150" , help="Plot DPI value")
  parser.add_argument("-t", "--style"       , type=str  , default=None  , help="List of styles to apply (comma-separated)")
  parser.add_argument("-v", "--verbosity"   , type=int  , default=0     , help="Verbosity level")
  return parser

def run(argv = None) :
  parser = make_parser()
  options = parser.parse_args()
  if not options :
    parser.print_help()
    return

  if options.style is not None : plt.style.use(options.style.split(','))
  try:
    width, height = tuple( [ float(dim) for dim in options.window.split('x') ] )
  except Exception as inst :
    raise ValueError('ERROR: expected window dimentions in (width)x(height) format.')

  llh = make_llh(options)
  pars = set_vals(llh.model, llh.data, options) # NP values are taken to be unscaled (i.e. not pulls)

  channels = options.channel.replace(' ', '').split(',') if options.channel is not None else list(llh.model.channels.keys())
  for channel in channels :
    if channel not in llh.model.channels : raise KeyError("ERROR: channel '%s' not found in model. Defined channels are: %s." % (channel, ', '.join(llh.model.channels.keys())))
  nchan = len(channels)
  ncols = int(math.sqrt(nchan))
  nrows = int(nchan/ncols + 0.5)

  samples = None
  if options.samples is not None :
    samples = []
    try :
      sample_specs = options.samples.replace(' ', '').split(',')
      for spec in sample_specs :
        spec_samples = []
        splits = spec.split(':')
        if len(splits) == 1 : splits = ['.*'] + splits
        channel_name, sample_name = splits
        for channel in llh.model.channels.values() :
          if channel.name != channel_name and channel_name != '.*' : continue
          matching_samples = [ name for name in channel.samples if re.match(sample_name, name) ]
          for name in matching_samples : spec_samples.append((channel.name, name))
        if len(spec_samples) == 0 :
          all_samples = ','.join(channel.samples)
          raise KeyError(f"ERROR: no samples found matching '{spec}', available samples are {all_samples}.")
        samples += spec_samples
    except:
      raise ValueError(f"ERROR: expected comma-separated list of [channel:]sample specifications, got '{sample_specs}'.")

  if not options.residuals :
    fig, axs = plt.subplots(nrows, ncols, figsize=(width, height), dpi=options.dpi, constrained_layout=True)
  else :
    fig, axs = plt.subplots(nrows*2, ncols, figsize=(width, height), dpi=options.dpi, constrained_layout=True, height_ratios=([2,1]*nrows))
  variations = parse_variations(llh, options)
  if options.residuals is None :
    make_plot(pars, llh, options, channels, canvas=(fig, axs), variations=variations, samples=samples)
  else :
    main_panels  = axs[0::2, :] if ncols > 1 else axs[0::2]
    resid_panels = axs[1::2, :] if ncols > 1 else axs[1::2]
    options_res = copy(options)
    options_res.y_range = None
    options_res.legend = None
    options_res.log_scale = False
    if options.residuals in ['True', 'all', 'yes', 'on'] :
      exclude = '.*'
    else :
      exclude = options.residuals.replace(' ', '').split(',')
    make_plot(pars, llh, options    , channels, canvas=(fig, main_panels ), variations=variations, samples=samples)
    make_plot(pars, llh, options_res, channels, canvas=(fig, resid_panels), variations=variations, samples=samples, exclude=exclude)
  if options.output_file is not None : plt.savefig(options.output_file)


def make_plot(pars, llh, options, channel_names, canvas = None, figsize = None, exclude = None, variations = None, samples = None) :
  xmin = None
  xmax = None
  ymin = None
  ymax = None
  if options.x_range is not None :
    try:
      xmin, xmax = [ float(p) for p in options.x_range.split(',') ]
    except Exception as inst :
      print(inst)
      raise ValueError('Invalid X-axis range specification %s, expected x_min,x_max' % options.x_range)
  if options.y_range is not None :
    try:
      ymin, ymax = [ float(p) for p in options.y_range.split(',') ]
    except Exception as inst :
      print(inst)
      raise ValueError('Invalid Y-axis range specification %s, expected y_min,y_max' % options.y_range)
  if exclude is None :
    exclude = options.plot_without
  elif options.plot_without is not None :
    exclude.append(options.plot_without)
  only = options.plot_alone
  if exclude is None and only is None :
    fig, axs = llh.model.plot(pars, data=llh.data, canvas=canvas, figsize=figsize, dpi=options.dpi, channel_names=channel_names,
                              plot_samples=samples, logy=options.log_scale, bin_width=options.bin_width, index_bins=options.index_bins,
                              legend=options.legend, variations=variations, labels=True, title=True)
  else :
    fig, axs = llh.model.plot(pars, data=llh.data, canvas=canvas, figsize=figsize, dpi=options.dpi, channel_names=channel_names,
                              plot_samples=samples, logy=options.log_scale, bin_width=options.bin_width, index_bins = options.index_bins,
                              legend=options.legend, variations=variations, labels=True, title=False, only=only, exclude=exclude)
  if xmin is not None :
    for ax in axs : ax.set_xlim(xmin, xmax)
  if ymin is not None :
    for ax in axs : ax.set_ylim(ymin, ymax)
  return fig, axs


def parse_variations(llh, options) :
  if options.variations is None : return None
  colors_pos = [ 'purple', 'green', 'darkblue', 'lime' ]
  colors_neg = [ 'darkred', 'red', 'orange', 'magenta' ]
  variations = []
  try :
    for spec in options.variations.replace(' ', '').split(',') :
      specfields = spec.split(':')
      varval = specfields[0]
      color = specfields[1] if len(specfields) == 2 else None
      var,val = varval.split('=')
      try :
        val = float(val)
      except:
        raise ValueError('Invalid numerical value %s.' % val)
      if var not in llh.model.pois and var not in llh.model.nps :
        raise KeyError('Parameter %s is not defined in the model.' % var)
      colors = colors_pos if val > 0 else colors_neg
      if color is None : color = colors[len(variations) % len(colors)]
      variations.append( (var, val, color,) )
  except Exception as inst :
    print(inst)
    raise ValueError('Invalid variations specification %s : should be a comma-separated list of var=val[:color] items' % options.variations)
  return variations

if __name__ == '__main__' : run()
