merge_models.py -o test_merge.json --name merged_model examples/high_stats_two_bins.json examples/high_stats_two_bkg.json

sed -e 's/^/@ /' test_merge.json

