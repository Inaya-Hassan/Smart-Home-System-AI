"""
make_datasets.py - builds the 3 CSV files used in the EnergyAI Colab notebook.

It runs the EnergyAI simulator (energy_engine.py) many times with different weather and
family routines, then records what the sensors and meters saw.

  hourly_energy.csv   idea 1  regression      : predict kWh used in one hour
  monthly_slab.csv    idea 2  regression      : predict month-end kWh
                      idea 4  classification  : predict slab risk (Safe / Warning / Breach)
  appliance_logs.csv  idea 7  classification  : normal vs abnormal appliance run

Run:  python make_datasets.py        (keep energy_engine.py in the same folder)
"""
import copy
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import energy_engine as E

BASE_ROUTINE = copy.deepcopy(E.ROUTINE)
N_MANAGED = 40        # runs with the AI slab guard ON  -> hourly + appliance data
N_UNMANAGED = 130     # runs with the slab guard OFF    -> month-end / slab-risk data


def time_of_day(h):
    if h >= 22 or h < 6:
        return 'Night'
    if h < 12:
        return 'Morning'
    if h < 18:
        return 'Afternoon'
    return 'Evening'


def perturb_routine(rng):
    """Every run the family wakes up / goes out up to 1 hour earlier or later."""
    out = {}
    for room, wins in BASE_ROUTINE.items():
        shift = int(rng.integers(-1, 2))
        out[room] = [(max(0, a + shift), min(24, b + shift)) for a, b in wins]
    return out


def pick_temp(rng):
    r = rng.random()
    if r < 0.30:
        return float(rng.uniform(18, 22))
    if r < 0.60:
        return float(rng.uniform(22, 25))
    return float(rng.uniform(25, 36))


def simulate(args):
    run_id, managed = args
    rng = np.random.default_rng(1000 + run_id)
    E.ROUTINE = perturb_routine(rng)
    base_temp = pick_temp(rng) if not managed else float(rng.uniform(18, 38))
    S = E.HomeEnergySystem(seed=run_id, base_temp=base_temp)
    S.managed = managed
    dt = E.STEP_MIN / 60.0

    # Real weather is not a perfect sine wave: add a slow drift (heat wave / cool spell) plus day-to-day
    # noise, so the future of the month is genuinely uncertain.
    drift = float(rng.normal(0, 3.0))
    ar = np.zeros(32)
    for d in range(1, 32):
        ar[d] = 0.7 * ar[d - 1] + rng.normal(0, 1.6)
    offs = drift * np.arange(32) / 30.0 + ar
    base_outdoor = S.outdoor
    S.outdoor = lambda h, _f=base_outdoor: _f(h) + offs[min(31, S.t_abs // 1440)]

    hours, apps_rows, monthly = {}, [], []
    acc = {a.name: {'start': None, 'min': 0, 'meter': None, 'temp': 0.0} for a in S.apps}
    prev_day = S.day
    day_units = [0.0]
    temp_sum, temp_n = 0.0, 0

    def flush(day):
        for name, d in acc.items():
            if d['min'] > 0:
                kw = next(a.kw for a in S.apps if a.name == name)
                apps_rows.append(dict(run_id=run_id, day=day + 1, appliance=name, start_hour=d['start'],
                                      duration_min=d['min'], avg_kw=kw, meter=d['meter'],
                                      outdoor_temp=d['temp'], is_peak_start=int(E.is_peak(d['start']))))
            d.update(start=None, min=0, meter=None, temp=0.0)

    while not S.finished:
        S.step()
        if S.finished:
            break
        hr = (S.t_abs // 60) % 24          # the engine decides at the END of each 10-min step
        d_idx = S.t_abs // 1440
        key = (d_idx, hr)
        h = hours.setdefault(key, dict(kwh=0.0, temp=0.0, occ=0.0, ac=0.0, lt=0.0, n=0, peak=int(E.is_peak(hr))))
        h['kwh'] += S.kw_total * dt
        h['temp'] += S.t_out
        h['occ'] += sum(z.occupied for z in S.zones)
        h['ac'] += sum(z.ac_mode != 'OFF' for z in S.zones if z.has_ac)
        h['lt'] += sum(z.light for z in S.zones)
        h['n'] += 1
        temp_sum += S.t_out
        temp_n += 1

        if S.day != prev_day:                      # a new day just started
            flush(prev_day)
            tot = sum(S.units.values())
            day_units.append(tot)
            if 3 <= S.day <= 28:
                elapsed = (S.t_abs - E.START_MIN) / 1440.0
                last3 = (day_units[-1] - day_units[-4]) / 3.0
                monthly.append(dict(run_id=run_id, day=S.day, units_so_far=tot, avg_daily_kwh=tot / elapsed,
                                    last3_avg_kwh=last3, avg_temp_so_far=temp_sum / temp_n,
                                    peak_share=S.peak_kwh / max(tot, 1e-6)))
            prev_day = S.day
        for a in S.apps:
            if a.state == 'RUNNING':
                d = acc[a.name]
                if d['start'] is None:
                    d['start'], d['meter'], d['temp'] = hr, a.assigned, S.t_out
                d['min'] += E.STEP_MIN
    flush(prev_day)

    final_total = sum(S.units.values())
    final_max = max(S.units.values())
    risk = 'Safe' if final_max < 170 else ('Warning' if final_max < 200 else 'Breach')
    for r in monthly:
        r['month_total_kwh'] = final_total
        r['slab_risk'] = risk

    hourly = []
    for (d_idx, hr), h in sorted(hours.items()):
        if h['n'] < 6:
            continue
        hourly.append(dict(run_id=run_id, day=d_idx + 1, hour=hr, time_of_day=time_of_day(hr),
                           outdoor_temp=h['temp'] / h['n'], occupied_rooms=h['occ'] / h['n'],
                           acs_on=h['ac'] / h['n'], lights_on=h['lt'] / h['n'], is_peak=h['peak'],
                           kwh=h['kwh']))
    return managed, hourly, apps_rows, (monthly if not managed else [])


def inject_anomalies(df, rng, rate=0.07):
    df = df.copy()
    df['abnormal'] = 0
    idx = rng.choice(df.index, size=int(len(df) * rate), replace=False)
    for i in idx:
        kind = rng.choice(['power', 'odd_hour', 'long'])
        if kind == 'power':                                 # fault / short-circuit / leak
            df.at[i, 'avg_kw'] *= rng.uniform(1.35, 2.2)
        elif kind == 'odd_hour':                            # runs when it should never run
            df.at[i, 'start_hour'] = int(rng.choice([18, 19, 20, 21, 1, 2, 3, 4]))
            df.at[i, 'is_peak_start'] = int(E.is_peak(df.at[i, 'start_hour']))
        else:                                               # left on
            df.at[i, 'duration_min'] = int(df.at[i, 'duration_min'] * rng.uniform(1.8, 4.0))
        df.at[i, 'abnormal'] = 1
    return df


def main():
    jobs = [(i, True) for i in range(N_MANAGED)] + [(100 + i, False) for i in range(N_UNMANAGED)]
    with Pool(os.cpu_count() or 2) as pool:
        results = pool.map(simulate, jobs)
    rng = np.random.default_rng(7)

    hourly = pd.DataFrame([r for m, h, _, _ in results if m for r in h])      # AI-managed runs only
    apps = pd.DataFrame([r for m, _, a, _ in results if m for r in a])
    monthly = pd.DataFrame([r for _, _, _, m in results for r in m])

    # make it behave like real sensors: meter noise (4 %) and temperature sensor noise
    hourly['kwh'] = (hourly['kwh'] * (1 + rng.normal(0, 0.04, len(hourly)))).round(4).clip(lower=0.01)
    hourly['outdoor_temp'] = (hourly['outdoor_temp'] + rng.normal(0, 0.4, len(hourly))).round(2)
    for c in ('occupied_rooms', 'acs_on', 'lights_on'):
        hourly[c] = hourly[c].round(2)

    apps['avg_kw'] = (apps['avg_kw'] * (1 + rng.normal(0, 0.04, len(apps)))).round(3)
    apps['outdoor_temp'] = apps['outdoor_temp'].round(1)
    apps = inject_anomalies(apps, rng)
    apps['energy_kwh'] = (apps['avg_kw'] * apps['duration_min'] / 60).round(3)

    for c in ('units_so_far', 'avg_daily_kwh', 'last3_avg_kwh', 'avg_temp_so_far', 'month_total_kwh'):
        monthly[c] = monthly[c].round(2)
    monthly['peak_share'] = monthly['peak_share'].round(3)

    hourly.to_csv('hourly_energy.csv', index=False)
    monthly.to_csv('monthly_slab.csv', index=False)
    apps.to_csv('appliance_logs.csv', index=False)
    print('hourly_energy.csv  ', hourly.shape)
    print('monthly_slab.csv   ', monthly.shape, monthly.drop_duplicates('run_id')['slab_risk'].value_counts().to_dict())
    print('appliance_logs.csv ', apps.shape, 'abnormal share %.3f' % apps['abnormal'].mean())


if __name__ == '__main__':
    main()
