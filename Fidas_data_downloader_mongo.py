#
# (C) 2023 ACCESS - Francesco Paparella.
#
#----------------------------------------------------------------------
#
# Downloads the monthly data file from the Palas Fidas 200 S station
# installed by ACCESS. Save the data both in the native .txt tabular format
# and in the netcdf format.
# The script polls the Fidas every 10 minutes, downloading the last saved
# .txt data file. The datafile is then also converted in netCDF format.
#
#
from ftplib import FTP
from fnmatch import fnmatch
import time as systime
import os
import signal
import functools
import pandas
from netCDF4 import Dataset
import numpy as np
from heat_indices import *

# MongoDB
from pymongo import MongoClient
from pymongo.errors import PyMongoError

# IP number and credentials of the Fidas 200S FTP server and relevant paths
from Fidas_credentials import *

# import the email code.
from email_notification import *

# ---------------------------------------------------------------------
# Paths & simple logging
# ---------------------------------------------------------------------

# Directory where this script lives
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Log directory & file (will be emailed on errors)
LOG_DIR = os.path.join(SCRIPT_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

LOG_FILE = os.path.join(LOG_DIR, "Fidas_data_downloader.log")

# Make sure the data target directory exists
os.makedirs(TARGET_PATH, exist_ok=True)


def log(msg, level="info"):
    """
    Append a timestamped, levelled message to the log file.

    level: 'info', 'warning', or 'error'
    """
    text = str(msg)
    # File only (stdout was causing duplicate lines when redirected
    # to the same log file via tee or shell redirection)
    try:
        with open(LOG_FILE, "a") as f:
            f.write(f"{systime.ctime()} [{level.upper()}] {text}\n")
    except Exception:
        # Logging should never kill the downloader
        pass


#------------------------------------------------
DownloadInterval = 60 * 10  # in seconds
MaxTimeAllowed = 60 * 5     # in seconds: ftp will be closed if transfer lasts longer
waitTime = 60 * 5           # in seconds

# Time in the netCDF file is in seconds elapsed from the basetime
# The time zone is saved in the time units info of the netcdf file.
basetime = np.datetime64('2020-01-01T00:00:00')
timezone = '+04:00'

# MongoDB configuration (matches station_status_monitor + sample docs)
MONGO_URI = ""
MONGO_DB_NAME = ""
MONGO_COLLECTION_NAME = ""


# Try to create a global Mongo client/collection. If it fails, we just skip DB writes.
def get_mongo_collection():
    """Return a live MongoDB collection handle or None if connection fails."""
    try:
        client = MongoClient(MONGO_URI)
        db = client[MONGO_DB_NAME]
        coll = db[MONGO_COLLECTION_NAME]
        return coll
    except PyMongoError as e:
        log(f"MongoDB connection error: {e}", level="error")
        return None


#---------------------------------------------------------------------
# Define a timeout decorator to avoid hanging file transfers.
# If the timer expires an error is raised and the decorated function
# is interrupted.
#

class FTPTimeoutError(Exception):
    pass


def timeout(seconds=10, error_message='Timer expired'):
    def decorator(func):
        def _handle_timeout(signum, frame):
            raise FTPTimeoutError(error_message)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            signal.signal(signal.SIGALRM, _handle_timeout)
            signal.alarm(seconds)
            try:
                result = func(*args, **kwargs)
            finally:
                signal.alarm(0)
            return result

        return wrapper

    return decorator


#---------------------------------------------------------------------
def open_ftp_get_file_list(ipnum, username, password, folder):
    ftplink = FTP(ipnum)
    ftplink.login(user=username, passwd=password)
    ftplink.cwd(folder)
    foldercontent = []
    ftplink.retrlines('LIST', foldercontent.append)
    return ftplink, foldercontent


#---------------------------------------------------------------------
def _parse_remote_sizes(foldercontent):
    """Parse file sizes from FTP LIST output for DUSTMONITOR data files.
    Returns a dict mapping filename -> size in bytes.
    """
    sizes = {}
    for line in foldercontent:
        parts = line.split()
        if len(parts) < 5:
            continue
        fname = parts[-1]
        if fnmatch(fname, 'DUSTMONITOR*.txt'):
            try:
                sizes[fname] = int(parts[4])
            except ValueError:
                pass
    return sizes


def files_to_be_downloaded(foldercontent, local_path):
    """Returns a list of files to be downloaded, chosen according to the
following criteria:
- always download the most recent (current month) data file.
- for previous months: download if missing locally, or if the local
  file is smaller than the remote copy (incomplete transfer from a
  prior timeout).
"""
    remote_sizes = _parse_remote_sizes(foldercontent)
    filenames = list(remote_sizes.keys())
    if not filenames:
        # Fallback to original parsing if size extraction failed
        filenames = [line.split(' ')[-1] for line in foldercontent]
        filenames = [fn for fn in filenames if fnmatch(fn, 'DUSTMONITOR*.txt')]
    if not filenames:
        return None
    year_month = [(fn[-11:-7], fn[-6:-4]) for fn in filenames]
    year_month.sort()
    current_ym = year_month[-1]
    to_be_downloaded = []
    for year, month in reversed(year_month):
        for fn in filenames:
            if fnmatch(fn, f'DUSTMONITOR*{year}_{month}.txt'):
                fname = fn
                break
        local_file = f"{local_path}/{fname}"
        if (year, month) == current_ym:
            # Current month file is still growing: always download.
            to_be_downloaded.append(fname)
        elif not os.path.exists(local_file):
            # Missing locally.
            to_be_downloaded.append(fname)
        elif fname in remote_sizes:
            # Previous month exists locally: re-download if incomplete.
            local_size = os.path.getsize(local_file)
            if local_size < remote_sizes[fname]:
                log(f"Incomplete local copy detected for {fname} "
                    f"(local: {local_size} bytes, "
                    f"remote: {remote_sizes[fname]} bytes). "
                    f"Scheduling re-download.")
                to_be_downloaded.append(fname)
    return to_be_downloaded if to_be_downloaded else None


#---------------------------------------------------------------------
@timeout(seconds=MaxTimeAllowed,
         error_message=f"Timeout while downloading data file.")
def _get_ftp_file(ftpobj, remote_fname, local_fname):
    with open(local_fname, 'wb') as fp:
        ftpobj.retrbinary(f"RETR {remote_fname}", fp.write)


def download_data_file(ftpobj, local_path, filename):
    """
    Download a file from the FTP server into local_path using a temporary name,
    then rename it to the final filename.
    """
    try:
        # Ensure the target directory exists
        os.makedirs(local_path, exist_ok=True)

        tmp_path = os.path.join(local_path, "temporary_dust_file.txt")

        _get_ftp_file(
            ftpobj=ftpobj,
            remote_fname=filename,
            local_fname=tmp_path,
        )
        os.rename(tmp_path, os.path.join(local_path, filename))
    except FTPTimeoutError as err:
        # Propagate timeout so it can be handled by the caller
        raise err


#-----------------------------------------------------------------
def _write_fidas_to_mongo(dustdata, heatIndices, sizes_labels, errors_arr, mongo_collection):
    """
    Insert / upsert Fidas rows into MongoDB with the schema used by all_stations_db.fidas_nyuad.

    Each row becomes one document, with:
      - datetime
      - scalar PM & met fields
      - alt PM fields
      - error bitmask & mode
      - heat indices (pT, feelLike, hIdx_nws, wbgt)
      - sizes (static channel edges)
      - spectra (row-wise size distribution)
    """
    if mongo_collection is None:
        log("Mongo collection is None: skipping MongoDB insert.", level="warning")
        return

    # Ensure alignment
    if len(dustdata) != len(heatIndices):
        log("Warning: dustdata and heatIndices length mismatch; skipping Mongo insert.", level="warning")
        return

    # Fixed sizes array (same for all docs)
    sizes_list = [float(x) for x in sizes_labels]

    inserted_or_updated = 0

    for idx in range(len(dustdata)):
        row = dustdata.iloc[idx]
        hi_row = heatIndices.iloc[idx]

        dt_val = row['date_time']
        if pandas.isna(dt_val):
            continue
        if hasattr(dt_val, "to_pydatetime"):
            dt_val = dt_val.to_pydatetime()

        # Spectra: values corresponding to the size channels
        spectra_row = row[sizes_labels].to_numpy().astype(float).tolist()

        # Build document matching the sample Mongo schema you showed
        try:
            doc = {
                "datetime": dt_val,
                # PM + core aerosol
                "PM1": row["PM1"],
                "PM2.5": row["PM2.5"],
                "PM4": row["PM4"],
                "PM10": row["PM10"],
                "PMtot": row["PMtot"],
                "Cn": row["Cn"],
                # meteorology
                "rH": row["rH"],
                "dewT": row["T_dew_point"],
                "T": row["T"],
                "p": row["p"],
                "Wspeed": row["wind speed"],
                "Wdir": row["wind direction"],
                "Wq": row["wind signal quality"],
                "prec": row["prec. int."],
                "ptype": row["prec. type"],
                # instrument state & flow
                "flowrate": row["flowrate"],
                "velocity": row["velocity"],
                "coincidence": row["coincidence"],
                "po": row["pump output"],
                "IADS_T": row["IADS T"],
                "cd": row["channel deviation"],
                "LED_T": row["LED T"],
                "errors": int(errors_arr[idx]),
                "mode": int(row["modus"]),
                # alternate / derived PM channels
                "PM1a": row["alt. PM#1"],
                "PM2.5a": row["alt. PM#2"],
                "PM4a": row["alt. PM#3"],
                "PM10a": row["alt. PM#4"],
                "PMtota": row["alt. PM#5"],
                "PM1c": row["alt. PM#6"],
                "PM2.5c": row["alt. PM#7"],
                "PM4c": row["alt. PM#8"],
                "PM10c": row["alt. PM#9"],
                "PMtotc": row["alt. PM#10"],
                "PMth": row["alt. PM#11"],
                "PMal": row["alt. PM#12"],
                "PMre": row["alt. PM#13"],
                # heat indices
                "pT": hi_row["pT"],
                "feelLike": hi_row["feelLike"],
                "hIdx_nws": hi_row["hIdx_nws"],
                "wbgt": hi_row["wbgt"],
                # size distribution
                "sizes": sizes_list,
                "spectra": spectra_row,
            }

            mongo_collection.update_one(
                {"datetime": dt_val},
                {"$set": doc},
                upsert=True
            )
            inserted_or_updated += 1
        except KeyError as ke:
            # If any expected column is missing, log and skip this row
            log(f"Mongo row {idx} skipped due to missing column: {ke}", level="warning")
        except PyMongoError as pe:
            log(f"MongoDB upsert error at index {idx}, datetime {dt_val}: {pe}", level="error")
            # If DB is unhappy, better break to avoid hammering it
            break

    log(f"MongoDB: upserted {inserted_or_updated} Fidas records into '{MONGO_DB_NAME}.{MONGO_COLLECTION_NAME}'.",
        level="info")


#-----------------------------------------------------------------
# Convert the data to netCDF format. For documentation on the units
# see the spreadsheet sent by <mara.brand@palas.de> on 3/28/23, 13:49
#
def convert_to_netCFD4(local_path, filename, heatIndices, mongo_collection=None):
    """Convert the monthly Palas Fidas 200S text file to netCDF4.

    This version has robust datetime handling and is compatible with the
    Fidas dashboard time parsing. It supports:
      * separate 'date' and 'time' columns (current files)
      * an existing 'date_time' column if present
      * 12-hour (AM/PM) and 24-hour time representations.
    """
    # Read raw text file without automatic datetime parsing
    dustdata = pandas.read_table(f"{local_path}/{filename}")

    # --- Robust datetime parsing (supports multiple timestamp formats) ---
    if 'date_time' in dustdata.columns and 'date' not in dustdata.columns:
        # Historic / alternate format with a combined datetime column
        dt_src = dustdata['date_time']
    else:
        # Standard case: separate date + time columns
        if not {'date', 'time'}.issubset(dustdata.columns):
            raise ValueError("Cannot find 'date' and 'time' columns in data file.")
        dt_src = (
            dustdata['date'].astype(str).str.strip() + ' ' +
            dustdata['time'].astype(str).str.strip()
        )

    dt_str = dt_src.astype(str).str.strip()
    lower = dt_str.str.lower()
    # Mark clearly invalid strings as missing
    invalid_mask = lower.isin(['nan', 'nat', '']) | lower.str.startswith('nan ')
    dt_str = dt_str.where(~invalid_mask, other=pandas.NA)

    # Parse datetimes; format='mixed' handles both 12h and 24h clocks
    # without the deprecated infer_datetime_format argument
    dustdata['date_time'] = pandas.to_datetime(
        dt_str,
        format='mixed',
        dayfirst=False,
        errors='coerce',
    )

    # Apply the same validity mask to the heat indices (if lengths match)
    valid_mask = ~dustdata['date_time'].isna()
    if hasattr(heatIndices, '__len__') and len(heatIndices) == len(dustdata):
        heatIndices = heatIndices[valid_mask].reset_index(drop=True)

    dustdata = dustdata[valid_mask].reset_index(drop=True)

    if dustdata.empty:
        raise ValueError(
            f"No valid timestamps found in {filename}; netCDF file not written.",
        )

    # Identify size-channel columns robustly by their header names
    cols = dustdata.columns
    size_start_label = '0.103730'
    size_end_label = '26.433582'
    try:
        start_idx = cols.get_loc(size_start_label)
        end_idx = cols.get_loc(size_end_label)
    except KeyError:
        # Fallback: use first/last columns whose names can be parsed as floats
        numeric_indices = []
        for name in cols:
            try:
                float(name)
            except (TypeError, ValueError):
                continue
            else:
                numeric_indices.append(cols.get_loc(name))
        if not numeric_indices:
            raise ValueError('Could not identify size-channel columns in data file.')
        start_idx = min(numeric_indices)
        end_idx = max(numeric_indices)

    sizes_labels = cols[start_idx:end_idx + 1]

    # ---------- Build netCDF ----------
    ncfile = Dataset(f"{local_path}/temporary_dust_file.nc", mode='w')
    ncfile.title = f"PALAS Fidas 200 S data - downloaded on {systime.ctime()}"
    # sizes
    sizes_dim = ncfile.createDimension('sizes', len(sizes_labels))
    sizes_var = ncfile.createVariable('sizes', np.float32, ('sizes',))
    sizes_var.units = f"µm"
    sizes_var.long_name = 'size classes of dust particles'
    sizes_var[:] = np.array([float(x) for x in sizes_labels])
    # Time
    time_dim = ncfile.createDimension('time', None)
    time_var = ncfile.createVariable('time', np.float64, ('time',))
    time_var.units = f"Seconds since {str(basetime)}{timezone}"
    time_var.long_name = 'time'
    time_var[:] = np.array([(t - basetime).astype('timedelta64[s]').astype(int)
                            for t in dustdata['date_time'].to_numpy().astype('datetime64[s]')])
    # PM1
    PM1 = ncfile.createVariable('PM1', np.float32, ('time',))
    PM1.units = 'µg/m³'
    PM1.long_name = 'dust concentration up to 1 µm size'
    PM1[:] = dustdata['PM1'].to_numpy()
    # PM2.5
    PM2_5 = ncfile.createVariable('PM2.5', np.float32, ('time',))
    PM2_5.units = 'µg/m³'
    PM2_5.long_name = 'dust concentration up to 2.5 µm size'
    PM2_5[:] = dustdata['PM2.5'].to_numpy()
    # PM4
    PM4 = ncfile.createVariable('PM4', np.float32, ('time',))
    PM4.units = 'µg/m³'
    PM4.long_name = 'dust concentration up to 4 µm size'
    PM4[:] = dustdata['PM4'].to_numpy()
    # PM10
    PM10 = ncfile.createVariable('PM10', np.float32, ('time',))
    PM10.units = 'µg/m³'
    PM10.long_name = 'dust concentration up to 10 µm size'
    PM10[:] = dustdata['PM10'].to_numpy()
    # PMtot
    PMtot = ncfile.createVariable('PMtot', np.float32, ('time',))
    PMtot.units = 'µg/m³'
    PMtot.long_name = 'total dust concentration'
    PMtot[:] = dustdata['PMtot'].to_numpy()
    # Cn
    Cn = ncfile.createVariable('Cn', np.float32, ('time',))
    Cn.units = 'particles/cm³'
    Cn.long_name = 'count number per volume'
    Cn[:] = dustdata['Cn'].to_numpy()
    # relative humidity
    rH = ncfile.createVariable('rH', np.float32, ('time',))
    rH.units = '%'
    rH.long_name = 'relative humidity'
    rH[:] = dustdata['rH'].to_numpy()
    # Dewpoint temperature
    dewT = ncfile.createVariable('dewT', np.float32, ('time',))
    dewT.units = '°C'
    dewT.long_name = 'dew point temperature'
    dewT[:] = dustdata['T_dew_point'].to_numpy()
    # temperature
    T = ncfile.createVariable('T', np.float32, ('time',))
    T.units = '°C'
    T.long_name = 'air temperature'
    T[:] = dustdata['T'].to_numpy()
    # pressure
    p = ncfile.createVariable('p', np.float32, ('time',))
    p.units = 'hPa'
    p.long_name = 'atmospheric pressure'
    p[:] = dustdata['p'].to_numpy()
    # wind speed
    Ws = ncfile.createVariable('Wspeed', np.float32, ('time',))
    Ws.units = 'Km/h'
    Ws.long_name = 'wind speed'
    Ws[:] = dustdata['wind speed'].to_numpy()
    # wind direction
    Wd = ncfile.createVariable('Wdir', np.float32, ('time',))
    Wd.units = '°'
    Wd.long_name = 'wind direction'
    Wd[:] = dustdata['wind direction'].to_numpy()
    # wind signal quality
    Wq = ncfile.createVariable('Wq', np.float32, ('time',))
    Wq.units = '%'
    Wq.long_name = 'wind signal quality'
    Wq[:] = dustdata['wind signal quality'].to_numpy()
    # precipitation intensity
    prec = ncfile.createVariable('prec', np.float32, ('time',))
    prec.units = 'l/m²/h'
    prec.long_name = 'precipitation intensity'
    prec[:] = dustdata['prec. int.'].to_numpy()
    # precipitation type
    pt = ncfile.createVariable('ptype', np.int16, ('time',))
    pt.units = ''
    pt.long_name = 'precipitation type'
    pt[:] = dustdata['prec. type'].to_numpy().astype(np.int16)
    # size spectra
    spectra_var = ncfile.createVariable('spectra', np.float32, ('time', 'sizes'))
    spectra_var.units = 'particles/cm³'
    spectra_var.long_name = 'size spectra: count number per volume in given size channel'
    spectra_var[:] = dustdata[sizes_labels].to_numpy()
    # flowrate
    fl = ncfile.createVariable('flowrate', np.float32, ('time',))
    fl.units = 'l/min'
    fl.long_name = 'flowrate'
    fl[:] = dustdata['flowrate'].to_numpy()
    # velocity
    v = ncfile.createVariable('velocity', np.float32, ('time',))
    v.units = 'm/s'
    v.long_name = 'velocity'
    v[:] = dustdata['velocity'].to_numpy()
    # coincidence
    co = ncfile.createVariable('coincidence', np.float32, ('time',))
    co.units = '%'
    co.long_name = 'coincidence'
    co[:] = dustdata['coincidence'].to_numpy()
    # pump output
    po = ncfile.createVariable('po', np.float32, ('time',))
    po.units = '%'
    po.long_name = 'pump output'
    po[:] = dustdata['pump output'].to_numpy()
    # IADS Temperature
    IADS_T = ncfile.createVariable('IADS_T', np.float32, ('time',))
    IADS_T.units = '°C - 318=not activated'
    IADS_T.long_name = 'IADS Temperature'
    IADS_T[:] = dustdata['IADS T'].to_numpy()
    # channel deviation
    cd = ncfile.createVariable('cd', np.float32, ('time',))
    cd.units = 'raw channels'
    cd.long_name = 'channel deviation'
    cd[:] = dustdata['channel deviation'].to_numpy()
    # LED Temperature
    LED_T = ncfile.createVariable('LED_T', np.float32, ('time',))
    LED_T.units = '°C'
    LED_T.long_name = 'LED Temperature'
    LED_T[:] = dustdata['LED T'].to_numpy()
    # Errors (bitmask)
    errors_arr = np.dot(
        dustdata[dustdata.columns[11:19]].to_numpy(),
        np.array([[1], [2], [4], [8], [16], [32], [64], [128]])
    ).astype(np.uint8).ravel()
    errors_var = ncfile.createVariable('errors', np.uint8, ('time',))
    errors_var.units = ''
    errors_var.long_name = (
        'errors: 1=flow; 2=coincidence; 4=pump; 8=weather station; '
        '16=IADS; 32=channel deviation; 64=LED temperature; 128=operation mode'
    )
    errors_var[:] = errors_arr
    # Operation mode
    mode = ncfile.createVariable('mode', np.uint8, ('time',))
    mode.units = ''
    mode.long_name = (
        'operation mode: 0=scope; 1=auto; 2=manual; 3=idle; 4=calib; 5=offset'
    )
    mode[:] = dustdata['modus'].to_numpy().astype(np.uint8)
    # PM1-ambient
    PM1a = ncfile.createVariable('PM1a', np.float32, ('time',))
    PM1a.units = 'µg/m³'
    PM1a.long_name = 'PM1 - ambient'
    PM1a[:] = dustdata['alt. PM#1'].to_numpy()
    # PM2.5-ambient
    PM2_5a = ncfile.createVariable('PM2.5a', np.float32, ('time',))
    PM2_5a.units = 'µg/m³'
    PM2_5a.long_name = 'PM2.5 - ambient'
    PM2_5a[:] = dustdata['alt. PM#2'].to_numpy()
    # PM4-ambient
    PM4a = ncfile.createVariable('PM4a', np.float32, ('time',))
    PM4a.units = 'µg/m³'
    PM4a.long_name = 'PM4 - ambient'
    PM4a[:] = dustdata['alt. PM#3'].to_numpy()
    # PM10-ambient
    PM10a = ncfile.createVariable('PM10a', np.float32, ('time',))
    PM10a.units = 'µg/m³'
    PM10a.long_name = 'PM10 - ambient'
    PM10a[:] = dustdata['alt. PM#4'].to_numpy()
    # PMtot-ambient
    PMtota = ncfile.createVariable('PMtota', np.float32, ('time',))
    PMtota.units = 'µg/m³'
    PMtota.long_name = 'PMtot - ambient'
    PMtota[:] = dustdata['alt. PM#5'].to_numpy()
    # PM1-classic
    PM1c = ncfile.createVariable('PM1c', np.float32, ('time',))
    PM1c.units = 'µg/m³'
    PM1c.long_name = 'PM1 - classic'
    PM1c[:] = dustdata['alt. PM#6'].to_numpy()
    # PM2.5-classic
    PM2_5c = ncfile.createVariable('PM2.5c', np.float32, ('time',))
    PM2_5c.units = 'µg/m³'
    PM2_5c.long_name = 'PM2.5 - classic'
    PM2_5c[:] = dustdata['alt. PM#7'].to_numpy()
    # PM4-classic
    PM4c = ncfile.createVariable('PM4c', np.float32, ('time',))
    PM4c.units = 'µg/m³'
    PM4c.long_name = 'PM4 - classic'
    PM4c[:] = dustdata['alt. PM#8'].to_numpy()
    # PM10-classic
    PM10c = ncfile.createVariable('PM10c', np.float32, ('time',))
    PM10c.units = 'µg/m³'
    PM10c.long_name = 'PM10 - classic'
    PM10c[:] = dustdata['alt. PM#9'].to_numpy()
    # PMtot-classic
    PMtotc = ncfile.createVariable('PMtotc', np.float32, ('time',))
    PMtotc.units = 'µg/m³'
    PMtotc.long_name = 'PMtot - classic'
    PMtotc[:] = dustdata['alt. PM#10'].to_numpy()
    # PM thoracic
    PMth = ncfile.createVariable('PMth', np.float32, ('time',))
    PMth.units = 'µg/m³'
    PMth.long_name = 'PM thoracic'
    PMth[:] = dustdata['alt. PM#11'].to_numpy()
    # PM alveolar
    PMal = ncfile.createVariable('PMal', np.float32, ('time',))
    PMal.units = 'µg/m³'
    PMal.long_name = 'PM alveolar'
    PMal[:] = dustdata['alt. PM#12'].to_numpy()
    # PM respirable
    PMre = ncfile.createVariable('PMre', np.float32, ('time',))
    PMre.units = 'µg/m³'
    PMre.long_name = 'PM respirable'
    PMre[:] = dustdata['alt. PM#13'].to_numpy()
    #
    pT_var = ncfile.createVariable('pT', np.float32, ('time',))
    pT_var.units = '°C'
    pT_var.long_name = 'Perceived Temperature'
    pT_var[:] = heatIndices['pT'].to_numpy()

    feelLike_var = ncfile.createVariable('feelLike', np.float32, ('time',))
    feelLike_var.units = '°C'
    feelLike_var.long_name = 'Feels Like'
    feelLike_var[:] = heatIndices['feelLike'].to_numpy()

    hIdx_nws_var = ncfile.createVariable('hIdx_nws', np.float32, ('time',))
    hIdx_nws_var.units = '°C'
    hIdx_nws_var.long_name = (
        'Heat Index (HI or HIdx) calculated using the National Weather Service (NWS) Heat Index formula'
    )
    hIdx_nws_var[:] = heatIndices['hIdx_nws'].to_numpy()

    wbgt_var = ncfile.createVariable('wbgt', np.float32, ('time',))
    wbgt_var.units = '°C'
    wbgt_var.long_name = 'Wet Bulb Globe Temperature'
    wbgt_var[:] = heatIndices['wbgt'].to_numpy()

    # Before closing, also write data to MongoDB (if configured)
    if mongo_collection is not None:
        _write_fidas_to_mongo(dustdata, heatIndices, sizes_labels, errors_arr, mongo_collection)
    else:
        log("MongoDB collection not provided to convert_to_netCFD4; skipping DB insert.",
            level="warning")

    ncfile.close()

    os.rename(f"{local_path}/temporary_dust_file.nc",
              f"{local_path}/{filename[:-4]}.nc")


#----------------------------------------------------------------------
# Main
#----------------------------------------------------------------------

while True:
    try:
        start_time = systime.time()
        log(f"--- ACCESS Fidas 200S data downloader - {systime.ctime()}.")

        # Get Mongo collection once per loop (fresh client each cycle)
        mongo_collection = get_mongo_collection()

        ftplink, foldercontent = open_ftp_get_file_list(IP_NUMBER, USERNAME, PASSWORD, DATADIR)
        log("Connection open. Fetching file list.")

        to_be_downloaded = files_to_be_downloaded(foldercontent, TARGET_PATH)

        if to_be_downloaded is None:
            raise ValueError(f"Data files not found in folder: {DATADIR}")

        for fname in to_be_downloaded:
            download_successful = False
            try:
                log(f"Downloading {fname}")
                download_data_file(ftplink, TARGET_PATH, fname)
                download_successful = True
            except FTPTimeoutError as err:
                # something went wrong. close the connection and try again after a while...
                log(str(err), level="error")
                ftplink.close()
                log(f"Problem in fetching {fname}: sleeping for {waitTime} seconds.", level="warning")

                attachment_path = LOG_FILE
                try:
                    send_email(SUBJECT, EMAIL_BODY, EMAIL_ADDRESSES, attachment_path)
                    log('Email notification sent!', level="info")
                except Exception as email_err:
                    log(f"Error while sending email notification: {email_err}", level="error")

                systime.sleep(waitTime)
                try:
                    ftplink, foldercontent = open_ftp_get_file_list(IP_NUMBER, USERNAME, PASSWORD, DATADIR)
                except Exception as err2:
                    log(str(err2), level="error")
                else:
                    log("Connection open.", level="info")
            else:
                # try converting in netCDF also if downloading raised a (recoverable) error.
                # the user might want to inspect the logfile anyway, so we still keep this.
                if download_successful:
                    log(f"Converting {fname} to netCDF4 (and MongoDB)", level="info")
                    heatIndices = calc_htci_from_file(TARGET_PATH, fname)
                    convert_to_netCFD4(TARGET_PATH, fname, heatIndices, mongo_collection=mongo_collection)

        ftplink.quit()
        log("All done. Connection closed.", level="info")

        elapsed_time = systime.time() - start_time
        sleep_time = max(0, DownloadInterval - elapsed_time)
        log(f"Sleeping for {sleep_time:.0f} seconds before next check.", level="info")
        systime.sleep(sleep_time)

    except Exception as e:
        log(f"{e}: Sleeping for {waitTime} seconds before retrying.", level="error")

        attachment_path = LOG_FILE
        try:
            send_email(SUBJECT, EMAIL_BODY, EMAIL_ADDRESSES, attachment_path)
            log('Email notification sent!', level="info")
        except Exception as email_err:
            log(f"Error while sending email notification: {email_err}", level="error")

        systime.sleep(waitTime)
