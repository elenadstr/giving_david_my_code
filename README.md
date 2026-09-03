# giving_david_my_code

## IVT_and_Storms
This directory is for looking at the IVT anomaly during storms (Figure 8).  
`storm_ivt_anomaly.py` is used to detect the IVT anomaly along the storm track. 
the storm tracks are slected and found in  `storm_tracks.ipynb`

## IVT_and_extremes
The code `IVT_composites_all_ensembles.py` (1)plots the IVT anomaly on the days 
preceeding the first day of a compound extreme, by member and ensemble mean (see 4panel dir); and 
(2) plots the IVT ensemble mean anomaly on the days preceeding the compound and 
compares two periods (see /2x1/ dir)
te plots are output in `IVT_anomaly_plots`. 

## Coincalc
Everything related to the first half of the paper (Figures 2-7). I think the simplest thing to 
do here is explain how to reproduce each figure. 

Figures 2-3: are in teh jupyter notebook: 
`/home/users/elena.dauster/giving_david_my_data/notebooks/timeseries_plots.ipynb`. It should all
run fine, so just press go and admire. 

Figures 4: you go to the directory: 
`/home/users/elena.dauster/giving_david_my_data/CoinCalc/` and run the command: 
>> python -m eca_analysis.run_region_4panel 
This will not take too long, output some data and the plot is going to be in the output dir
you select, currently: 
`/home/users/elena.dauster/giving_david_my_data/data/CC_compound_outputs/wales_4panel/Wales_comparison_4panel.png`

Figure 5: go to the directory: 
`/home/users/elena.dauster/giving_david_my_data/CoinCalc/` and run the command: 
>> python -m eca_analysis.run_region_maps
This should go to this directory :
`/home/users/elena.dauster/giving_david_my_data/data/CC_compound_outputs/colouring_regions.png`

Figure 6-7: go to directory: 
`/home/users/elena.dauster/giving_david_my_data/CoinCalc/` and run the command: 
>> python  -m eca_analysis.run_attribution_plots
This should go to this director: 
`/home/users/elena.dauster/giving_david_my_data/data/CC_compound_outputs/attribution/figs`
under `compound_event_decomposition.png` and `rolling_gamma_AR_Storm.png`. 
_4
Figure 8: go to directory: 
`/home/users/elena.dauster/giving_david_my_data/IVT_and_storms/`
and the plot in the jupyter notebook: `storm_tracks.ipynb`. 
This might have a bug since the directory which contains the data will have proabbly been 
deleted. I have saved all the storm track and storm IVT data under qump1, here: 
`/data/users/qump1/data/qump_hadgem3/GA7/COUPLED/storms` unless david moved it.

Figure 9: go to directory: 
`/home/users/elena.dauster/giving_david_my_data/CoinCalc/` and run the command: 
>> python -m eca_analysis.run_mslp_composites
N.B this is a pretty heavy operation, i run this on a Spice interactive session. 