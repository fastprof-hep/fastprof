merge_samples.py  -m examples/high_stats_two_signals.json \
   -s SR1:Signal=Signal1+Signal2:xs1 \
   -o test_high_stats_merged_signals.json
sed -e 's/^/@ /' test_high_stats_merged_signals.json
echo
poi_scan.py -m test_high_stats_merged_signals.json -y xs1=0:20:20 -o test_sample_merge -x

