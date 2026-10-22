"""Load MAG + SPAN-I data for encounters E9-E24 (the pre-merged data files
used for training only cover E1-E8), merged into the same schema used
throughout: Datetime, B_r, Bmag, B_t, B_n, V_r, V_t, V_n, Vmag, V_nr, ProtonDensity.

Uses pyspedas only to download the CDF files (downloadonly=True, which works
reliably), then reads them directly with cdflib -- pyspedas's own tplot-store
step silently no-ops in this environment (data_quants stays empty even though
the load call reports success), so get_data()/tplot_names() cannot be trusted.
"""
import cdflib
import numpy as np
import pandas as pd
import pyspedas.projects.psp as psp

ENCOUNTER_DATES = {
    "E9":  "2021-08-09",
    "E10": "2021-11-17",
    "E11": "2022-02-21",  # no data available (consistent with old table)
    "E12": "2022-06-05",
    "E13": "2022-09-09",
    "E14": "2022-12-12",
    "E15": "2023-03-13",
    "E16": "2023-06-21",
    "E17": "2023-09-26",
    "E18": "2023-12-25",
    "E19": "2024-04-01",
    "E20": "2024-07-01",
    "E21": "2024-10-02",
    "E22": "2024-12-19",
    "E23": "2025-03-23",
    "E24": "2025-06-14",
}


def _cdf_epoch_to_datetime(epoch):
    return pd.to_datetime(cdflib.cdfepoch.to_datetime(epoch))


def load_encounter_day(date_str: str) -> pd.DataFrame:
    t0 = pd.Timestamp(date_str)
    t1 = t0 + pd.Timedelta(days=1)
    time_range = [t0.strftime("%Y-%m-%d %H:%M"), t1.strftime("%Y-%m-%d %H:%M")]

    mag_files = psp.fields(trange=time_range, datatype="mag_RTN_4_Sa_per_Cyc",
                            time_clip=True, downloadonly=True)
    if not mag_files:
        raise RuntimeError(f"No MAG files for {date_str}")
    fmag = cdflib.CDF(mag_files[0])
    t_b = _cdf_epoch_to_datetime(fmag.varget("epoch_mag_RTN_4_Sa_per_Cyc"))
    B = fmag.varget("psp_fld_l2_mag_RTN_4_Sa_per_Cyc")
    fields = pd.DataFrame({"Datetime": t_b, "B_r": B[:, 0], "B_t": B[:, 1], "B_n": B[:, 2]})

    spi_files = psp.spi(trange=time_range, time_clip=True, downloadonly=True)
    if not spi_files:
        raise RuntimeError(f"No SPAN-I files for {date_str}")
    fspi = cdflib.CDF(spi_files[0])
    t_i = _cdf_epoch_to_datetime(fspi.varget("Epoch"))
    dens = fspi.varget("DENS")
    vel = fspi.varget("VEL_RTN_SUN")
    ions = pd.DataFrame({
        "Datetime": t_i, "V_r": vel[:, 0], "V_t": vel[:, 1], "V_n": vel[:, 2],
        "ProtonDensity": dens,
    })

    fields = fields.replace([np.inf, -np.inf], np.nan).dropna().sort_values("Datetime")
    ions = ions.replace([np.inf, -np.inf], np.nan).dropna().sort_values("Datetime")
    ions = ions[(ions["Datetime"] >= t0) & (ions["Datetime"] < t1)]
    fields = fields[(fields["Datetime"] >= t0) & (fields["Datetime"] < t1)]

    merged = pd.merge_asof(ions, fields, on="Datetime", direction="nearest",
                            tolerance=pd.Timedelta("3s")).dropna(subset=["B_r", "B_t", "B_n"])
    merged["Bmag"] = np.sqrt(merged.B_r**2 + merged.B_t**2 + merged.B_n**2)
    merged["Vmag"] = np.sqrt(merged.V_r**2 + merged.V_t**2 + merged.V_n**2)
    merged["V_nr"] = np.sqrt(merged.V_t**2 + merged.V_n**2)
    return merged.reset_index(drop=True)
