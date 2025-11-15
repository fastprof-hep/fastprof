reparam_model.py -m examples/high_stats_two_bins.json \
   -p xx1=0:0:20 \
   -e "totalXX=linear_combination:xx1*2#xs2*1" \
   -n SR1:Signal:totalXX \
   -r xs1 \
   -o test_high_stats_two_bins_xx1.json
#poi_scan.py -m examples/high_stats_two_bins.json -y xs1=0:20:20 -o test_reparam_xs1 -x
sed -e 's/^/@ /' test_high_stats_two_bins_xx1.json
echo
poi_scan.py -m test_high_stats_two_bins_xx1.json -d examples/high_stats_two_bins.json -y xx1=0:20:20 -o test_reparam_xx1 -x

