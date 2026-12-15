# Data dictionary

All positions in µm, times in s, diffusion coefficients in µm²/s.

## tables/tracks_all.parquet (and wells/*/tracks.parquet)
One row per track.

| column | dtype | description |
|---|---|---|
| `track_id` | str | unique track key, `<movie_id>_t<track_index>` |
| `movie_id` | str | unique movie key |
| `experiment` | str | imaging experiment (date_cellline_replicate) |
| `cell_line` | str | Calu-3 or LLC |
| `replicate` | str | replicate label from folder name (D1, D2) |
| `well_id` | str | unique well key |
| `variant` | str | Wuhan (ancestral), Omicron BA.1 or NL63 |
| `virus` | str | SARS-CoV-2 or HCoV-NL63 |
| `virus_state` | str | NL63 only: active / inactive (na for SARS-CoV-2) |
| `core_comparison` | bool | True for SARS-CoV-2 wells (the Wuhan vs Omicron question) |
| `inoculum_uL` | float64 | µL of virus stock added (empty for LLC) |
| `acq_window` | str | t0 (right after virus addition), 30min, 60min |
| `frame_interval_s` | float64 | time between frames of this movie (s) |
| `qc_pass` | bool | False for movies to exclude (see README, QC flags) |
| `track_index` | int64 | position of the track in the TrackMate XML / DC-MSS files of its movie (0-based) |
| `n_spots` | int64 | localisations in tracks |
| `start_frame` | int64 | first frame |
| `end_frame` | int64 | last frame |
| `mean_x` | float64 | mean x (µm) |
| `mean_y` | float64 | mean y (µm) |
| `min_x` | float64 | bounding box (µm) |
| `max_x` | float64 | bounding box (µm) |
| `min_y` | float64 | bounding box (µm) |
| `max_y` | float64 | bounding box (µm) |
| `n_gaps` | int64 | frames inside the track without a localisation (TrackMate gap closing) |
| `duration_s` | float64 | (end_frame - start_frame) x frame interval |
| `trackmate_track_id` | float64 | TrackMate TRACK_ID |
| `in_land_analysis` | bool | track is in the Land analysis (appeared after the movie started) |
| `switch_Duration_all` | float64 | from the MATLAB SwitchAll file: track duration (s) |
| `switch_Numsegments_all` | float64 | SwitchAll: number of DC-MSS segments |
| `switch_Srate_all` | float64 | SwitchAll: switching rate as computed in MATLAB (1/s) |
| `switch_Duration_land` | float64 | same, Land analysis |
| `switch_Numsegments_land` | float64 | same, Land analysis |
| `switch_Srate_land` | float64 | same, Land analysis |
| `frac_confined` | float64 | same, confined |
| `frac_directed` | float64 | same, directed |
| `frac_free` | float64 | same, free |
| `frac_immobile` | float64 | fraction of the track's points in immobile segments (All analysis, class_final) |
| `frac_unclassified` | float64 | same, segments too short to classify |
| `n_segments_all` | int64 | number of DC-MSS segments (All analysis) |
| `land_first_class` | str | class_final of the first Land segment |
## tables/segments_all.parquet (and wells/*/segments.parquet)
One row per DC-MSS segment. Adjacent segments share their boundary point.

| column | dtype | description |
|---|---|---|
| `track_id` | str | unique track key, `<movie_id>_t<track_index>` |
| `movie_id` | str | unique movie key |
| `experiment` | str | imaging experiment (date_cellline_replicate) |
| `cell_line` | str | Calu-3 or LLC |
| `replicate` | str | replicate label from folder name (D1, D2) |
| `well_id` | str | unique well key |
| `variant` | str | Wuhan (ancestral), Omicron BA.1 or NL63 |
| `virus` | str | SARS-CoV-2 or HCoV-NL63 |
| `virus_state` | str | NL63 only: active / inactive (na for SARS-CoV-2) |
| `core_comparison` | bool | True for SARS-CoV-2 wells (the Wuhan vs Omicron question) |
| `inoculum_uL` | float64 | µL of virus stock added (empty for LLC) |
| `acq_window` | str | t0 (right after virus addition), 30min, 60min |
| `frame_interval_s` | float64 | time between frames of this movie (s) |
| `qc_pass` | bool | False for movies to exclude (see README, QC flags) |
| `analysis` | str | All (every track) or Land (landing tracks only) |
| `track_index` | int64 | position of the track in the TrackMate XML / DC-MSS files of its movie (0-based) |
| `seg_idx` | int64 | segment number within the track (0-based) |
| `n_segments` | int64 | DC-MSS segments (All + Land) |
| `start_idx` | Int64 | first point of the segment, 1-based index into the track's points (sorted by frame) |
| `end_idx` | Int64 | last point, 1-based, inclusive |
| `class_code` | Int64 | DC-MSS class code: 0 immobile, 1 confined, 2 free, 3 directed, empty = unclassified |
| `mss_slope` | float64 | slope of the moment scaling spectrum |
| `gen_D_moment0` | float64 | generalised diffusion coefficient for moment order 0 (DC-MSS) |
| `gen_D_moment1` | float64 | generalised diffusion coefficient for moment order 1 (DC-MSS) |
| `gen_D_moment2` | float64 | generalised diffusion coefficient for moment order 2 (DC-MSS) |
| `gen_D_moment3` | float64 | generalised diffusion coefficient for moment order 3 (DC-MSS) |
| `gen_D_moment4` | float64 | generalised diffusion coefficient for moment order 4 (DC-MSS) |
| `gen_D_moment5` | float64 | generalised diffusion coefficient for moment order 5 (DC-MSS) |
| `gen_D_moment6` | float64 | generalised diffusion coefficient for moment order 6 (DC-MSS) |
| `scaling_power_moment0` | float64 | scaling power for moment order 0 (DC-MSS) |
| `scaling_power_moment1` | float64 | scaling power for moment order 1 (DC-MSS) |
| `scaling_power_moment2` | float64 | scaling power for moment order 2 (DC-MSS) |
| `scaling_power_moment3` | float64 | scaling power for moment order 3 (DC-MSS) |
| `scaling_power_moment4` | float64 | scaling power for moment order 4 (DC-MSS) |
| `scaling_power_moment5` | float64 | scaling power for moment order 5 (DC-MSS) |
| `scaling_power_moment6` | float64 | scaling power for moment order 6 (DC-MSS) |
| `D` | float64 | diffusion coefficient of the segment from the MSD (µm²/s) |
| `conf_radius` | float64 | confinement radius (µm), DC-MSS column 20 |
| `center_x` | float64 | segment centre x (µm) |
| `center_y` | float64 | segment centre y (µm) |
| `n_points` | int64 | end_idx - start_idx + 1 |
| `start_frame` | Int64 | first frame |
| `end_frame` | Int64 | last frame |
| `start_time_s` | float64 | start_frame x frame interval |
| `duration_s` | float64 | (end_frame - start_frame) x frame interval |
| `class_dcmss` | str | class assigned by DC-MSS |
| `class_final` | str | class after reclassification (confined below the D threshold -> immobile); use this by default |
## wells/*/spots/<movie_id>.parquet
One row per localisation. Intensity columns are missing values where `qc_intensity` is none or partial.

| column | dtype | description |
|---|---|---|
| `track_id` | str | unique track key, `<movie_id>_t<track_index>` |
| `movie_id` | str | unique movie key |
| `track_index` | int32 | position of the track in the TrackMate XML / DC-MSS files of its movie (0-based) |
| `frame` | int32 | frame number |
| `time_s` | float64 | frame x frame interval (s) |
| `x` | float64 | x position (µm) |
| `y` | float64 | y position (µm) |
| `spot_id` | Int64 | TrackMate spot ID |
| `quality` | float32 | TrackMate detection quality |
| `radius` | float32 | TrackMate spot radius (µm) |
| `mean_intensity_ch1` | float32 | TrackMate spot feature, channel 1 (counts) |
| `median_intensity_ch1` | float32 | TrackMate spot feature, channel 1 (counts) |
| `min_intensity_ch1` | float32 | TrackMate spot feature, channel 1 (counts) |
| `max_intensity_ch1` | float32 | TrackMate spot feature, channel 1 (counts) |
| `total_intensity_ch1` | float32 | TrackMate spot feature, channel 1 (counts) |
| `std_intensity_ch1` | float32 | TrackMate spot feature, channel 1 (counts) |
| `contrast_ch1` | float32 | TrackMate spot feature, channel 1 (counts) |
| `snr_ch1` | float32 | TrackMate spot feature, channel 1 (counts) |
## metadata/movies.csv


| column | dtype | description |
|---|---|---|
| `movie_id` | str | unique movie key |
| `well_id` | str | unique well key |
| `experiment` | str | imaging experiment (date_cellline_replicate) |
| `cell_line` | str | Calu-3 or LLC |
| `variant` | str | Wuhan (ancestral), Omicron BA.1 or NL63 |
| `virus_state` | str | NL63 only: active / inactive (na for SARS-CoV-2) |
| `acq_window` | str | t0 (right after virus addition), 30min, 60min |
| `movie_number` | int64 | movie number from the original file name |
| `exposure_ms` | float64 | camera exposure (ms) |
| `frame_interval_s` | float64 | time between frames of this movie (s) |
| `n_tracks` | int64 | tracks in the movie |
| `n_spots` | int64 | localisations in tracks |
| `n_segments` | int64 | DC-MSS segments (All + Land) |
| `last_frame_with_track` | int64 | last frame that holds a tracked particle |
| `qc_pass` | bool | False for movies to exclude (see README, QC flags) |
| `qc_frame_interval` | str | frame interval check |
| `qc_intensity` | str | ok / partial / none: TrackMate spot features available |
| `qc_classification` | str | reclassification matching check |
| `qc_note` | str | free-text note |
| `source_movie_name` | str | original TrackMate file name stem |
| `source_well_folder` | str | original well folder |
| `trackmate_version` | str | TrackMate version |
| `trackmate_export_date` | str | TrackMate export date |
## metadata/wells.csv


| column | dtype | description |
|---|---|---|
| `well_id` | str | unique well key |
| `folder` | str | folder name under wells/ |
| `experiment` | str | imaging experiment (date_cellline_replicate) |
| `date` | str | imaging date |
| `cell_line` | str | Calu-3 or LLC |
| `replicate` | str | replicate label from folder name (D1, D2) |
| `well_number` | int64 | well on the plate |
| `virus` | str | SARS-CoV-2 or HCoV-NL63 |
| `variant` | str | Wuhan (ancestral), Omicron BA.1 or NL63 |
| `virus_state` | str | NL63 only: active / inactive (na for SARS-CoV-2) |
| `core_comparison` | bool | True for SARS-CoV-2 wells (the Wuhan vs Omicron question) |
| `inoculum_uL` | float64 | µL of virus stock added (empty for LLC) |
| `acq_windows` | str | acquisition windows present |
| `n_movies` | int64 | movies in the well |
| `n_tracks` | int64 | tracks in the movie |
| `particle_label_original` | str | label from the original annotation |
| `source_well_folder` | str | original well folder |
## metadata/experiments.csv


| column | dtype | description |
|---|---|---|
| `experiment` | str | imaging experiment (date_cellline_replicate) |
| `date` | str | imaging date |
| `cell_line` | str | Calu-3 or LLC |
| `replicate` | str | replicate label from folder name (D1, D2) |
| `source_folder` | str | extracted data folder |
| `raw_folder` | str | raw data location |
| `n_wells` | int64 | wells |
| `n_movies` | int64 | movies in the well |
| `n_tracks` | int64 | tracks in the movie |
