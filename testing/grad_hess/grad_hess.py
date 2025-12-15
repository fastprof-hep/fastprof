from fastprof import Model, Data, Profiler
model = Model.create('examples/high_stats_two_bins.json')
data = Data(model).load('examples/high_stats_two_bins.json')
prof = Profiler(data)
print('@', str(prof.gradient(model.ref_pars)).replace('\n', '\n@ '))
print('@', str(prof.hessian(model.ref_pars)).replace('\n', '\n@ '))

