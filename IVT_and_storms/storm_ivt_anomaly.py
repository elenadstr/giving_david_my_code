import sys
import os
import huracanpy
import huracanpy.diags
import huracanpy.utils
import huracanpy.utils.category as category
import huracanpy.utils.geography as geography
import huracanpy.utils.time as time
import huracanpy.diags.climato
from huracanpy.diags.track_stats import extremum_vals
from huracanpy.diags.etc_diagnostics import make_longs_cyclic_counts
from huracanpy.diags.etc_diagnostics import make_track_density_lines
from huracanpy.diags.climato import freq_nomean
from huracanpy.diags.etc_plots import etc_stats
from huracanpy.diags.etc_plots import feature_density
from huracanpy.diags.etc_plots import plot_season_basin_gen
from huracanpy.diags.etc_plots import plot_season_basin_all
from huracanpy.diags.etc_plots import etc_interannual
from huracanpy.diags.etc_plots import etc_interannual_many
from huracanpy.diags.etc_plots import plot_points
from huracanpy.diags.etc_plots import plot_tracks
import huracanpy._data._TRACK as TRACK
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import datetime
import cftime
import numpy as np
import xarray as xr
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point
import seaborn as sns
import pandas as pd

import iris
import iris.coords as icoords
import iris.cube as icube
import iris.coord_categorisation
import datetime
from collections import Counter
import logging
# Set logging level to WARNING to avoid debug logs
logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)
import iris.analysis.cartography as icart
import iris.plot as iplt


#-----------------------------------------------------------------------------------------------------
def adjust_date(date, offset = 15):
    year = int(date[:4])
    month = int(date[4:6])
    day = int(date[6:])

    day += offset
    if day > 30:
        day = day -30
        month += 1
    elif day < 1:
        day = 30 + day #day is negative, so (+) to avoid positive from double negative
        month -= 1

    if month > 12:
        month = 1
        year += 1
    elif month < 1:
        month = 12
        year -= 1

    return f'{year:04d}{month:02d}{day:02d}'

def add_cols(datain, suitenumberin=0, suitenamein="", membernumberin=0, scenarionamein="", resolutionin="", periodin="", seasonin="", calendar=None):
    """
    add extra cols
    """
    # copy a variable
    suite = datain.vorticity.copy()
    # set it to suite number everywhere
    suite[:] = suitenumberin
    # add it as an extra coordinate and change from a coordinate to a variable
    datain = datain.assign_coords(suite=suite).reset_coords("suite")

    # suite name
    suitename = datain.basin.copy()
    suitename[:] = suitenamein
    datain = datain.assign_coords(suitename=suitename).reset_coords("suitename")

    # copy a variable
    membernumber = datain.vorticity.copy()
    # set it to member number everywhere
    membernumber[:] = membernumberin
    # add it as an extra coordinate and change from a coordinate to a variable
    datain = datain.assign_coords(membernumber=membernumber).reset_coords("membernumber")
    
    # scenario
    scenarioname = datain.basin.copy()
    scenarioname[:] = scenarionamein
    datain = datain.assign_coords(scenarioname=scenarioname).reset_coords("scenarioname")

    # resolution
    resolution = datain.basin.copy()
    resolution[:] = resolutionin
    datain = datain.assign_coords(resolution=resolution).reset_coords("resolution")

    # season
    season_etc = datain.basin.copy()
    season_etc[:] = seasonin
    datain = datain.assign_coords(season_etc=season_etc).reset_coords("season_etc")
    
    # period
    period = datain.basin.copy()
    period[:] = periodin
    datain = datain.assign_coords(period=period).reset_coords("period")

    # add extra basins
    lat_name = "lat"
    lon_name = "lon"
    ukbasin = datain.basin.copy()
    ukbasin_value = geography.get_basin(datain[lon_name], datain[lat_name], convention="ETCUK")
    datain = datain.assign_coords(ukbasin=ukbasin_value).reset_coords("ukbasin")
    ns30basin = datain.basin.copy()
    ns30basin_value = geography.get_basin(datain[lon_name], datain[lat_name], convention="ETC30")
    datain = datain.assign_coords(ns30basin=ns30basin_value).reset_coords("ns30basin")

    # add time as year, month, day, hour
    timevalues = time.expand_time(datain, time_name="time")
    
    return datain

def add_climate_season_year(datain, calendar=None):
    """
    add climate seasons
    """
    tracks = datain.groupby("track_id")
    if calendar is None:
        data_subset = []
        for track_id, data_id in tracks:
            # get all the years for this track
            years_id = data_id.year
            months_id = data_id.month
            # print("years", years_id)
            # copy lat to make a blank array
            climate_season_year_id = data_id["lat"].values.copy()
            # fill in all points with the max year for this track
            # this sets Dec from year-1 to same year as Jan and Feb for DJF
            # it track is only in Dec, need to add one to year
            climate_year = years_id.max()
            if months_id[-1] == 12:
                climate_year = climate_year + 1
            climate_season_year_id[:] = climate_year
            # now make into an xarray
            climate_season_year_xr = xr.DataArray(climate_season_year_id, dims="record")
            # add to the data
            data_id["climate_season_year"] = climate_season_year_xr
            # append this track
            data_subset.append(data_id)
        # make into a single dataset
        data = xr.concat(data_subset, dim="record")
    return data

DO_INTERACTIVE_PLOTS = True
SEASONS_ETC = ["JJA", "SON"]

# a nice North Atlantic projection
projection_near_natl =ccrs.NearsidePerspective(
    central_longitude=340.0,
    central_latitude=58.0,
    satellite_height=35785831,
    false_easting=0,
    false_northing=0,
    globe=None
)

# contour levels for plots
# levels_tden = np.arange(0, 11, 0.5)
# levels_tden = [0,1,2,3,4,5,7.5,10,12.5,15,17.5,20]
levels_tden = np.arange(0, 41, 1.0)
levels_tden_d = np.arange(-2, 2.1, 0.1)
levels_tden_r = np.arange(-5, 5.25, 0.25)
levels_life = np.arange(0, 10, 1)

stashes = ['ap977', 'ar095', 'au084']
ensembles = ['2335','1649','0000','1554','1649','1843','1935','2123','2242','2305','2491','2868','1113']
ensembles = ['0000']
seasons = ['jja', 'son']


storms_all_ensembles = {}

ap977_files = []
ar095_files = []
au084_files = []

for ensemble in ensembles:
    for year in range(1979, 2006): 
        for season in seasons:
            #------------------------- ap977 is for 1970 - 2010 ---------------------
            stash = 'ap977'
            path_file = f'/data/users/qump1/data/qump_hadgem3/GA7/COUPLED/indices/storm_tracks/{stash}/ML_VOR850_06h/{stash}-r001i1p0{ensemble}/TRACKS/{stash}-r001i1p0{ensemble}a.pc{year}{season}/NH/ff_trs_pos.date'
            ap977_files.append(path_file)

    for year in range(2006, 2077):
        for season in seasons:
            stash = 'ar095'
            path_file = f'/data/users/qump1/data/qump_hadgem3/GA7/COUPLED/indices/storm_tracks/{stash}/ML_VOR850_06h/{stash}-r001i1p0{ensemble}/TRACKS/{stash}-r001i1p0{ensemble}a.pc{year}{season}/NH/ff_trs_pos.date'
            ar095_files.append(path_file)

    for year in range(2077, 2080):
        for season in seasons:
            stash = 'au084'
            path_file = f'/data/users/qump1/data/qump_hadgem3/GA7/COUPLED/indices/storm_tracks/{stash}/ML_VOR850_06h/{stash}-r001i1p0{ensemble}/TRACKS/{stash}-r001i1p0{ensemble}a.pc{year}{season}/NH/ff_trs_pos.date'
            au084_files.append(path_file)

def string_to_cftime(date_str, calendar='360_day'):
    """Convert YYYYMMDD string to cftime datetime object"""
    year = int(date_str[:4])
    month = int(date_str[4:6])
    day = int(date_str[6:8])
    return cftime.datetime(year, month, day, 0, 0, 0, 0, calendar=calendar, has_year_zero=True)

compound_start_date = pd.read_csv(f'/home/users/elena.dauster/Documents/python/CoinCalc/data/events_yyyymmdd/p110{ensemble}_events_20mmh_compound.csv')

compound_jja = compound_start_date[compound_start_date['start_date'].astype(str).str[4:6].isin(['06','07','08', '09'])]
compound_filtered = compound_jja[compound_jja['extreme_days'] >= 2]
compound_all = compound_filtered[['start_date', 'length_days']].dropna()
    
compound_start = compound_all.apply(lambda row: adjust_date(str(row['start_date']), offset= -1 ), axis=1)
compound_end = compound_all.apply(lambda row: adjust_date(str(row['start_date']), offset= (row['length_days'] -1 ) ), axis=1)           #-1 because it includes the first day
compound_window = {'start_date': compound_start, 'end_date': compound_end}

compound_window_df = pd.DataFrame(compound_window)

compound_window_df['start_datetime'] = compound_window_df['start_date'].apply(lambda x: string_to_cftime(str(x)))
compound_window_df['end_datetime'] = compound_window_df['end_date'].apply(lambda x: string_to_cftime(str(x)))


# function to check if a storm overlaps with any compound window
def storm_overlaps_compound_windows(storm_times, compound_windows):
    for _, window in compound_windows.iterrows():
        start = window['start_datetime']
        end = window['end_datetime']
        
        # Check if any storm time falls within this window
        for storm_time in storm_times:
            if start <= storm_time <= end:
                return True
    return False

all_storms = []
track_id_first_track = 0

for file_path in ap977_files:
    storm = TRACK.load(file_path, calendar='360_day', track_id_first_track=track_id_first_track)
    # reset first trackid of next file to 1 after the current last track
    track_id_first_track = track_id_first_track + np.max(storm.track_id) + 1
    all_storms.append(storm)

for file_path in ar095_files:
    storm = TRACK.load(file_path, calendar='360_day', track_id_first_track=track_id_first_track)
    # reset first trackid of next file to 1 after the current last track
    track_id_first_track = track_id_first_track + np.max(storm.track_id) + 1
    all_storms.append(storm)

for file_path in au084_files:
    storm = TRACK.load(file_path, calendar='360_day', track_id_first_track=track_id_first_track)
    # reset first trackid of next file to 1 after the current last track
    track_id_first_track = track_id_first_track + np.max(storm.track_id) + 1
    all_storms.append(storm)

# concatenatew all storms
all_storms_combined = xr.concat(all_storms, dim='record')

# filter for storms overlapping with compound windows
compound_and_storms = []
unique_track_ids = np.unique(all_storms_combined['track_id'].values)

for track_id in unique_track_ids:
    # get all records for this track
    track_mask = all_storms_combined['track_id'].values == track_id
    track_times = all_storms_combined['time'].values[track_mask]
    
    # check if this track overlaps with any compound window
    if storm_overlaps_compound_windows(track_times, compound_window_df):
        # keep the entire track
        compound_and_storms.append(all_storms_combined.isel(record=track_mask))

print(f"\nTotal filtered storms: {len(compound_and_storms)}")

# combine all filtered storms into a single dataset
compound_and_storm_filtered = xr.concat(compound_and_storms, dim='record')

#CS = compound storm, i.e storms occuring during compund events
CS_group_by_ID = compound_and_storm_filtered.groupby('track_id')

# filter storms by time period using boolean indexing
mask_1979_2080 = (compound_and_storm_filtered['time'].dt.year >= 1979) & (compound_and_storm_filtered['time'].dt.year <= 2079)
CS_1979_2080 = compound_and_storm_filtered.isel(record=mask_1979_2080)

#mask_1979_2020 = (compound_and_storm_filtered['time'].dt.year >= 1979) & (compound_and_storm_filtered['time'].dt.year <= 2020)
#CS_1979_2020 = compound_and_storm_filtered.isel(record=mask_1979_2020)
    
#mask_2040_2079 = (compound_and_storm_filtered['time'].dt.year >= 2040) & (compound_and_storm_filtered['time'].dt.year <= 2079)
#CS_2040_2079 = compound_and_storm_filtered.isel(record=mask_2040_2079)

CS_all_info = huracanpy.utils.add_all_info(
            compound_and_storm_filtered,
            lat_name="lat",
            lon_name="lon",
            wind_name=None,
            slp_name=None,
            slp_units="hPa",
            basin_convention="ETC",
            calendar="360_day"
        )

CS_all_info_1979_2080 = huracanpy.utils.add_all_info(
            CS_1979_2080,
            lat_name="lat",
            lon_name="lon",
            wind_name=None,
            slp_name=None,
            slp_units="hPa",   
            basin_convention="ETC",
            calendar="360_day")

#CS_all_info_1979_2020 = huracanpy.utils.add_all_info(
#            CS_1979_2020,
#            lat_name="lat",
#            lon_name="lon",
#            wind_name=None,
#            slp_name=None,
#            slp_units="hPa",   
#            basin_convention="ETC",
#            calendar="360_day")

#CS_all_info_2040_2079 = huracanpy.utils.add_all_info(
#            CS_2040_2079,
#            lat_name="lat",
#            lon_name="lon",
#            wind_name=None,
#            slp_name=None,
#            slp_units="hPa",
#            basin_convention="ETC",
#            calendar="360_day")


CS_all_info= add_cols(CS_all_info, suitenumberin=0, suitenamein="ap977", membernumberin=0, scenarionamein="", seasonin="JJA",resolutionin="N96", periodin="")
CS_all_info = add_climate_season_year(CS_all_info)
tracks = CS_all_info.groupby("track_id")

CS_all_info_1979_2080 = add_cols(CS_all_info_1979_2080, suitenumberin=0, suitenamein="ap977", membernumberin=0, scenarionamein="", seasonin="JJA",resolutionin="N96", periodin="1979-2080")
CS_all_info_1979_2080 = add_climate_season_year(CS_all_info_1979_2080)
tracks_1979_2080 = CS_all_info_1979_2080.groupby("track_id")

#CS_all_info_1979_2020 = add_cols(CS_all_info_1979_2020, suitenumberin=0, suitenamein="ap977", membernumberin=0, scenarionamein="", seasonin="JJA",resolutionin="N96", periodin="1979-2020")
#CS_all_info_1979_2020 = add_climate_season_year(CS_all_info_1979_2020)
#tracks_1979_2020 = CS_all_info_1979_2020.groupby("track_id")

#CS_all_info_2040_2079 = add_cols(CS_all_info_2040_2079, suitenumberin=0, suitenamein="ar095", membernumberin=0, scenarionamein="", seasonin="JJA",resolutionin="N96", periodin="2040-2079")
#CS_all_info_2040_2079 = add_climate_season_year(CS_all_info_2040_2079)
#tracks_2040_2079 = CS_all_info_2040_2079.groupby("track_id")


#------------------------- UK only --------------------------------
# get UK storms basin
CS_all_info_UK  = huracanpy.utils.add_all_info(CS_all_info, lat_name="lat", lon_name="lon", wind_name=None, slp_name=None, slp_units="hPa", basin_convention="ETCUK", calendar="360_day")
tracks_uk = CS_all_info_UK.groupby("track_id")

CS_all_info_uk_1979_2080 = huracanpy.utils.add_all_info(CS_1979_2080, lat_name="lat", lon_name="lon", wind_name=None, slp_name=None, slp_units="hPa", basin_convention="ETCUK", calendar="360_day")
CS_all_info_uk_1979_2080 = add_cols(CS_all_info_uk_1979_2080, suitenumberin=0, suitenamein="ap977", membernumberin=0, scenarionamein="", seasonin="JJA",resolutionin="N96", periodin="1979-2080")
CS_all_info_uk_1979_2080 = add_climate_season_year(CS_all_info_uk_1979_2080)
tracks_uk_1979_2080 = CS_all_info_uk_1979_2080.groupby("track_id")

#CS_all_info_uk_1979_2020 = huracanpy.utils.add_all_info(CS_1979_2020, lat_name="lat", lon_name="lon", wind_name=None, slp_name=None, slp_units="hPa", basin_convention="ETCUK", calendar="360_day")
#CS_all_info_uk_1979_2020 = add_cols(CS_all_info_uk_1979_2020, suitenumberin=0, suitenamein="ap977", membernumberin=0, scenarionamein="", seasonin="JJA",resolutionin="N96", periodin="1979-2020")
#CS_all_info_uk_1979_2020 = add_climate_season_year(CS_all_info_uk_1979_2020)
#tracks_uk_1979_2020 = CS_all_info_uk_1979_2020.groupby("track_id")

#CS_all_info_uk_2040_2079 = huracanpy.utils.add_all_info(CS_2040_2079, lat_name="lat", lon_name="lon", wind_name=None, slp_name=None, slp_units="hPa", basin_convention="ETCUK", calendar="360_day")
#CS_all_info_uk_2040_2079 = add_cols(CS_all_info_uk_2040_2079, suitenumberin=0, suitenamein="ap977", membernumberin=0, scenarionamein="", seasonin="JJA",resolutionin="N96", periodin="2040-2079")
#CS_all_info_uk_2040_2079 = add_climate_season_year(CS_all_info_uk_2040_2079)
#tracks_uk_2040_2079 = CS_all_info_uk_2040_2079.groupby("track_id")


# now get the tracks that cross the UK
# need to get the ETCUK basins
# these are the full tracks that have at least one ETCUK point
data_uk = []
icount = 0
total_count = 0
for tracki, datai in tracks_uk:
    iiuk = np.where(datai.basin.values == "ETCUK")[0]
    if len(iiuk) > 1:
        data_uk.append(datai)
        icount = icount + 1
        total_count = total_count + len(datai.basin.values)
#print(icount, total_count, len(data_uk))
data_uk_only = xr.concat(data_uk, dim="record")  

#--------- 1979_2080     --------------
data_uk_1979_2080 = []
icount = 0
total_count = 0
for tracki, datai in tracks_uk_1979_2080:
    iiuk = np.where(datai.basin.values == "ETCUK")[0]
    if len(iiuk) > 1:
        data_uk_1979_2080.append(datai)
        icount = icount + 1
        total_count = total_count + len(datai.basin.values)
print('1979_2080', icount, total_count, len(data_uk_1979_2080))
data_uk_only_1979_2080 = xr.concat(data_uk_1979_2080, dim="record")  


##--------- 1979_2020 --------------
#data_uk_1979_2020 = []
#icount = 0
#total_count = 0
#for tracki, datai in tracks_uk_1979_2020:
#    iiuk = np.where(datai.basin.values == "ETCUK")[0]
#    if len(iiuk) > 1:
#        data_uk_1979_2020.append(datai)
#        icount = icount + 1
#        total_count = total_count + len(datai.basin.values)
#print('1979_2020', icount, total_count, len(data_uk_1979_2020))
#data_uk_only_1979_2020 = xr.concat(data_uk_1979_2020, dim="record")  
#
##--------- 2040_2079 --------------
#data_uk_2040_2079 = []
#icount = 0
#total_count = 0
#for tracki, datai in tracks_uk_2040_2079:   
#    iiuk = np.where(datai.basin.values == "ETCUK")[0]
#    if len(iiuk) > 1:
#        data_uk_2040_2079.append(datai)
#        icount = icount + 1
#        total_count = total_count + len(datai.basin.values)
#print('2040_2079', icount, total_count, len(data_uk_2040_2079))
#data_uk_only_2040_2079 = xr.concat(data_uk_2040_2079, dim="record")



def _to_dataset(obj):
    #if obj is an xarray groupby, return the underlying Dataset via .obj; else return as-is
    return getattr(obj, "obj", obj)

def _to_groupby(obj):
    # if alredy as GroupBy (has .groups), return as-is; else group by track_id
    if hasattr(obj, "groups"):
        return obj
    return obj.groupby("track_id")

# make sure we got  datasets (not GroupBy) before creating groupbys
data_uk_only = _to_dataset(data_uk_only)
data_uk_only_1979_2080 = _to_dataset(data_uk_only_1979_2080)

#data_uk_only = _to_dataset(data_uk_only)
#data_uk_only_1979_2020 = _to_dataset(data_uk_only_1979_2020)
#data_uk_only_2040_2079 = _to_dataset(data_uk_only_2040_2079)

# create groupbys for plotting only , to keep datasets intact
#tracks_uk_only_1979_2020 = _to_groupby(data_uk_only_1979_2020)
#tracks_uk_only_2040_2079 = _to_groupby(data_uk_only_2040_2079)


#===================================================================================#




import sys
import os
import huracanpy
import huracanpy.diags
import huracanpy.utils
import huracanpy.utils.category as category
import huracanpy.utils.geography as geography
import huracanpy.utils.time as time
import huracanpy.diags.climato
from huracanpy.diags.track_stats import extremum_vals
from huracanpy.diags.etc_diagnostics import make_longs_cyclic_counts
from huracanpy.diags.etc_diagnostics import make_track_density_lines
from huracanpy.diags.climato import freq_nomean
from huracanpy.diags.etc_plots import etc_stats
from huracanpy.diags.etc_plots import feature_density
from huracanpy.diags.etc_plots import plot_season_basin_gen
from huracanpy.diags.etc_plots import plot_season_basin_all
from huracanpy.diags.etc_plots import etc_interannual
from huracanpy.diags.etc_plots import etc_interannual_many
from huracanpy.diags.etc_plots import plot_points
from huracanpy.diags.etc_plots import plot_tracks
import huracanpy._data._TRACK as TRACK

import datetime
import cftime
import numpy as np
import xarray as xr

import iris
import iris.coords as icoords
import iris.cube as icube
import iris.coord_categorisation
import datetime
from collections import Counter
import logging
# Set logging level to WARNING to avoid debug logs
logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)
import iris.analysis.cartography as icart
import iris.plot as iplt

#------------------------------------------------------------------------------------
def filter_tracks_by_bbox(tracks_groupby, lat_min, lat_max, lon_min, lon_max):
    """
    Extract only the portions of tracks that fall within the bounding box.
    
    Parameters:
    -----------
    tracks_groupby : DatasetGroupBy object
    lat_min, lat_max : float
        Latitude bounds
    lon_min, lon_max : float
        Longitude bounds
    
    Returns:
    --------
    xarray.Dataset : Combined dataset with only points inside bounding box
    """
    filtered_tracks = []
    
    for track_id, track_data in tracks_groupby:
        # get lat/lon values
        lats = track_data['lat'].values
        lons = track_data['lon'].values
        
        # nomalise lons if needed (convert to -180 to 180 range)
        lons_normalized = np.where(lons > 180, lons - 360, lons)
        
        # createmask for points within bounding box
        mask = (
            (lats >= lat_min) & (lats <= lat_max) &
            (lons_normalized >= lon_min) & (lons_normalized <= lon_max))
        
        # only keep this track if it has at least one point in the box
        if mask.any():
            filtered_track = track_data.isel(record=mask)
            filtered_tracks.append(filtered_track)
    
    # concte all filtered tracks
    if filtered_tracks:
        return xr.concat(filtered_tracks, dim='record')
    else:
        return None

# exatrctthe tracka nd coords for each track
def extract_track_coords_and_times(tracks_groupby):
    """
    Extract lon, lat, and time for each track.
    Returns a dictionary: {track_id: {'lon': array, 'lat': array, 'time': array}}
    """
    track_info = {}
    
    for track_id, track_data in tracks_groupby:
        track_info[track_id] = {
            'lon': track_data['lon'].values,
            'lat': track_data['lat'].values,
            'time': track_data['time'].values
        }
    
    return track_info

def sample_ivt_along_tracks(track_info, ivt_data):
    """
    Sample IVT anomaly values along each storm track.
    
    Parameters:
    -----------
    track_info : dict from extract_track_coords_and_times()
    ivt_data : xarray DataArray with IVT anomalies (dims: time, latitude, longitude)
    
    Returns:
    --------
    dict: {track_id: {'lon': array, 'lat': array, 'time': array, 'ivt': array}}
    """
    track_ivt = {}
    
    for track_id, info in track_info.items():
        lons = info['lon']
        lats = info['lat']
        times = info['time']
        
        ivt_values = []
        for i in range(len(lons)):
            try:
                # Normalise longitude to match IVT data range (-180 to 180)
                lon_i = lons[i]
                if lon_i > 180:
                    lon_i = lon_i - 360
                
                # Select IVT at this location and time using correct coord names
                ivt_val = ivt_data.sel(
                    time=times[i],
                    latitude=lats[i],
                    longitude=lon_i,
                    method='nearest'
                ).values
                ivt_values.append(float(ivt_val))
            except Exception as e:
                ivt_values.append(np.nan)
        
        track_ivt[track_id] = {
            'lon': lons,
            'lat': lats,
            'time': times,
            'ivt': np.array(ivt_values)
        }
    
    return track_ivt

def dict_to_xarray(track_ivt_dict):
    """convert track dictionary to xarray Dataset for saving"""
    datasets = []
    for track_id, data in track_ivt_dict.items():
        n_points = len(data['lon'])
        ds = xr.Dataset({
            'lon': (['point'], data['lon']),
            'lat': (['point'], data['lat']),
            'time': (['point'], data['time']),
            'ivt': (['point'], data['ivt'])
        }, coords={'track_id': track_id})
        datasets.append(ds)
    return xr.concat(datasets, dim='track_id')
#----------------------------------------------------------------------------------------------------
ensembles_dict = {'0000',
                  '1113',
                  '1554',
                  '1649',
                  '1843',
                  '1935',
                  '2123',
                  '2242',
                  '2305',
                  '2335',
                  '2491',
                  '2868'}


save_dir = '/data/users/elena.dauster/storms/tracks'

for ensemble in ensembles_dict:
    # Load xarray datasets
    #data_uk_only           = xr.open_dataset(f'{save_dir}/data_uk_only_{ensemble}.nc')
    #data_uk_only_1979_2020 = xr.open_dataset(f'{save_dir}/data_uk_only_1979_2020_{ensemble}.nc')
    data_uk_only_2040_2079 = xr.open_dataset(f'{save_dir}/data_uk_only_2040_2079_{ensemble}.nc')

    CS_all_info            = xr.open_dataset(f'{save_dir}/CS_all_info_{ensemble}.nc')
    #CS_all_info_1979_2020  = xr.open_dataset(f'{save_dir}/CS_all_info_1979_2020_{ensemble}.nc')
    CS_all_info_2040_2079  = xr.open_dataset(f'{save_dir}/CS_all_info_2040_2079_{ensemble}.nc')

    # Recreate groupbys (these can't be saved, but are trivial to recreate)
    #tracks_uk_only_1979_2020 = data_uk_only_1979_2020.groupby("track_id")
    tracks_uk_only_2040_2079 = data_uk_only_2040_2079.groupby("track_id")

    lat_min, lat_max = 30, 51
    lon_min, lon_max = -81, -42

    #tracks of storms that pass through uk dring compound, and only the points of those tracks that are within the bounding box (along US coast)
    #tracks_uk_bbox_1979_2020 = filter_tracks_by_bbox(tracks_uk_only_1979_2020, lat_min, lat_max, lon_min, lon_max)
    tracks_uk_bbox_2040_2079 = filter_tracks_by_bbox(tracks_uk_only_2040_2079,lat_min, lat_max,lon_min, lon_max)

    # getting the ivt anom data
    #IVT_anomaly_1980_20 = iris.load_cube(f'/data/users/elena.dauster/IVT/IVT_anomaly/IVT_anomaly_1980_20_r001i1p0{ensemble}.nc')
    #IVT_anomaly_1980_20_xr = xr.DataArray.from_iris(IVT_anomaly_1980_20)

    IVT_anomaly_2040_80 = iris.load_cube(f'/data/users/elena.dauster/IVT/IVT_anomaly/IVT_anomaly_2040_80_r001i1p0{ensemble}_ref_2040_2080_clim.nc')
    IVT_anomaly_2040_80_xr = xr.DataArray.from_iris(IVT_anomaly_2040_80)

    #uk_tracks_1979_2020 = extract_track_coords_and_times(tracks_uk_only_1979_2020)
    uk_tracks_2040_2079 = extract_track_coords_and_times(tracks_uk_only_2040_2079)


    # Sample IVT along UK tracks
    #uk_tracks_ivt_1979_2020 = sample_ivt_along_tracks(uk_tracks_1979_2020, IVT_anomaly_1980_20_xr)
    uk_tracks_ivt_2040_2079 = sample_ivt_along_tracks(uk_tracks_2040_2079, IVT_anomaly_2040_80_xr)

    save_dir = '/data/users/elena.dauster/storms/tracks'

    #uk_ivt_1979_2020_xr = dict_to_xarray(uk_tracks_ivt_1979_2020)
    #uk_ivt_1979_2020_xr.to_netcdf(f'{save_dir}/uk_tracks_ivt_1979_2020_{ensemble}.nc')

    uk_ivt_2040_2079_xr = dict_to_xarray(uk_tracks_ivt_2040_2079)
    uk_ivt_2040_2079_xr.to_netcdf(f'{save_dir}/uk_tracks_ivt_2040_2079_{ensemble}_ref_2040_2080_clim.nc')
