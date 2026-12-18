"""
energy_engine.py  -  AI back-end for EnergyAI
Smart Home Energy Management Using Intelligent Agents (10 Marla, 3 floors, 17 zones)

No GUI code lives here. The Tkinter front-end (energyai_app.py) only reads this
object and calls step() / toggle_occupancy() / request_manual() / run_ga().

AI techniques
  1. Model-based utility-based agent  -> lights, AC set-points, load shedding, appliance pausing
  2. Constraint Satisfaction (CSP)    -> which meter (M1/M2) feeds every active load
                                         (backtracking + MRV + forward checking)
  3. Genetic Algorithm                -> 24-hour off-peak schedule of flexible appliances
"""
import math
import random
from dataclasses import dataclass

# --------------------------------------------------------------------------- constants
SLAB_LIMIT = 200.0        # kWh protected-slab ceiling per meter
SAFE_BUFFER = 185.0       # CSP prunes a meter from the domain at this level
WARN_LEVEL = 170.0
MAX_KW = 6.5              # max load per meter
PEAK_START, PEAK_END = 18, 22
PEAK_MULT = 2.2
RATE = 12.0               # Rs per kWh (off-peak)
STEP_MIN = 10             # simulated minutes per step
MONTH_DAYS = 30
BASE_KW = 0.08            # fridge + router + standby
METERS = ('M1', 'M2')
SETPOINT = {'COMFORT': 24, 'ECO': 26}
START_MIN = 6 * 60        # simulation starts 06:00 on day 1


def clamp(x, a, b):
    return max(a, min(b, x))


def is_peak(h):
    return PEAK_START <= int(h) < PEAK_END


def tariff(h):
    return PEAK_MULT if is_peak(h) else 1.0


def ac_power(t_out, sp):
    """Inverter AC electrical draw (kW) for a given outdoor temperature and set-point."""
    return 0.5 * (0.2 + 0.09 * max(0.0, t_out - sp))


# --------------------------------------------------------------------------- data model
@dataclass
class Zone:
    zid: int
    name: str
    floor: int
    rect: tuple
    kind: str
    has_ac: bool
    light_kw: float
    exterior: bool
    windowless: bool
    occupied: bool = False
    override_until: int = -1
    light: bool = False
    ac_mode: str = 'OFF'
    temp: float = 28.0
    ac_kw: float = 0.0


@dataclass
class Appliance:
    name: str
    kw: float
    dur: int
    allowed: list
    period: int
    offset: int
    need: bool = False
    start: int = None
    meter: str = 'M1'
    assigned: str = 'M1'
    done_min: int = 0
    manual: bool = False
    state: str = 'IDLE'
    why: str = ''


# 10 Marla house plan: every floor is a 24 x 18 grid. rect = (u0, v0, u1, v1)
ZONE_SPECS = [
    # name, floor, rect, kind, has_ac, light_kw, exterior, windowless
    ("Garage",       0, (0, 0, 7, 10),   "garage",  False, 0.04, False, True),
    ("Living Room",  0, (7, 0, 17, 10),  "living",  True,  0.09, False, False),
    ("Kitchen",      0, (17, 0, 24, 10), "kitchen", False, 0.08, False, False),
    ("Bedroom G1",   0, (0, 10, 8, 18),  "bed",     True,  0.06, False, False),
    ("Bath G1",      0, (8, 10, 12, 18), "bath",    False, 0.02, False, True),
    ("Bath G2",      0, (12, 10, 16, 18), "bath",   False, 0.02, False, True),
    ("Bedroom G2",   0, (16, 10, 24, 18), "bed",    True,  0.06, False, False),
    ("Bedroom 1",    1, (0, 0, 8, 7),    "bed",     True,  0.06, False, False),
    ("Bath 1",       1, (8, 0, 11, 7),   "bath",    False, 0.02, False, True),
    ("Bedroom 2",    1, (11, 0, 19, 7),  "bed",     True,  0.06, False, False),
    ("Bath 2",       1, (19, 0, 24, 7),  "bath",    False, 0.02, False, True),
    ("Sitting Area", 1, (0, 7, 24, 12),  "sitting", True,  0.07, False, False),
    ("Bedroom 3",    1, (0, 12, 8, 18),  "bed",     True,  0.06, False, False),
    ("Bath 3",       1, (8, 12, 11, 18), "bath",    False, 0.02, False, True),
    ("Balcony",      1, (11, 12, 24, 18), "balcony", False, 0.02, True, False),
    ("Barsati",      2, (1, 1, 10, 8),   "barsati", True,  0.05, False, False),
    ("Open Terrace", 2, (0, 0, 24, 18),  "terrace", False, 0.06, True, False),
]

# family routine: hour windows in which each zone is occupied
ROUTINE = {
    "Garage": [(7, 8), (17, 18)],
    "Living Room": [(8, 10), (13, 15), (19, 23)],
    "Kitchen": [(6, 8), (12, 14), (18, 20)],
    "Bedroom G1": [(22, 24), (0, 7)],
    "Bath G1": [(6, 7), (22, 23)],
    "Bath G2": [(7, 8), (21, 22)],
    "Bedroom G2": [(23, 24), (0, 7)],
    "Bedroom 1": [(23, 24), (0, 8)],
    "Bath 1": [(7, 8)],
    "Bedroom 2": [(14, 17), (23, 24), (0, 8)],
    "Bath 2": [(8, 9), (22, 23)],
    "Sitting Area": [(10, 12), (16, 19)],
    "Bedroom 3": [(15, 18), (23, 24), (0, 7)],
    "Bath 3": [(6, 7), (23, 24)],
    "Balcony": [(7, 9), (17, 19)],
    "Barsati": [(11, 14), (20, 22)],
    "Open Terrace": [(18, 20)],
}


def make_appliances():
    return [
        Appliance('Water Pump', 0.75, 1, list(range(5, 17)), 1, 0),
        Appliance('Washing Machine', 0.5, 2, list(range(9, 16)), 2, 0),
        Appliance('Electric Iron', 1.0, 1, list(range(10, 17)), 2, 1),
        Appliance('EV / UPS Charger', 1.2, 2, [0, 1, 2, 3, 4, 22], 3, 0),
    ]


# --------------------------------------------------------------------------- CSP
class MeterCSP:
    """
    Variables : Main_House_Supply + one feeder per running appliance
    Domains   : {'M1', 'M2'}
    Constraints: units[m] < 185 (safety buffer, hard cap 200), per-meter load <= 6.5 kW
    Search    : backtracking, MRV variable ordering, forward checking.
    """

    def __init__(self):
        self.nodes = 0
        self.backtracks = 0
        self.pruned = []
        self.failed = False

    def solve(self, loads, prefs, units, current):
        self.nodes = 0
        self.backtracks = 0
        self.pruned = [m for m in METERS if units[m] >= SAFE_BUFFER]
        dt = STEP_MIN / 60.0
        domains = {}
        for v, kw in loads.items():
            domains[v] = [m for m in METERS
                          if units[m] < SAFE_BUFFER and units[m] + kw * dt < SLAB_LIMIT and kw <= MAX_KW]
            if not domains[v]:
                return None

        def order(v, dom):
            if v == 'Main_House_Supply':
                dom = sorted(dom, key=lambda m: units[m])
                if current in dom and abs(units['M1'] - units['M2']) < 6.0:
                    dom.remove(current)
                    dom.insert(0, current)
                return dom
            pref = prefs.get(v)
            return sorted(dom, key=lambda m: (m != pref, units[m]))

        def bt(doms, assign, ml):
            if len(assign) == len(loads):
                return dict(assign)
            todo = [v for v in loads if v not in assign]
            v = min(todo, key=lambda x: (len(doms[x]), -loads[x]))          # MRV
            for m in order(v, doms[v]):
                self.nodes += 1
                if ml[m] + loads[v] > MAX_KW:
                    continue
                ml2 = dict(ml)
                ml2[m] += loads[v]
                newd = {u: list(d) for u, d in doms.items()}
                ok = True
                for u in todo:                                               # forward checking
                    if u == v:
                        continue
                    newd[u] = [x for x in newd[u] if ml2[x] + loads[u] <= MAX_KW]
                    if not newd[u]:
                        ok = False
                        break
                if not ok:
                    self.backtracks += 1
                    continue
                assign[v] = m
                res = bt(newd, assign, ml2)
                if res:
                    return res
                del assign[v]
                self.backtracks += 1
            return None

        return bt(domains, {}, {'M1': 0.0, 'M2': 0.0})


# --------------------------------------------------------------------------- GA
class ScheduleGA:
    """Chromosome = [(start_hour, meter), ...] one gene per appliance."""

    def __init__(self, pop=30, gens=60, seed=None):
        self.pop = pop
        self.gens = gens
        self.rng = random.Random(seed)

    def cost_of(self, ind, apps, units, forecast):
        cost = 0.0
        load = [0.0] * 24
        kwh = {'M1': 0.0, 'M2': 0.0}
        for a, (s, m) in zip(apps, ind):
            for h in range(s, s + a.dur):
                hh = h % 24
                load[hh] += a.kw
                cost += a.kw * tariff(hh)
                cost += a.kw * forecast[hh] * 0.05            # prefer quiet hours
                if is_peak(hh):
                    cost += 8.0                                 # peak-hour penalty
            kwh[m] += a.kw * a.dur
        for hh in range(24):
            if load[hh] > 1.6:                                  # too many appliances together
                cost += (load[hh] - 1.6) * 3.0
            if load[hh] > 0 and load[hh] + forecast[hh] > MAX_KW * 0.8:
                cost += (load[hh] + forecast[hh] - MAX_KW * 0.8) * 5.0
        for m in METERS:                                         # slab violation
            tot = units[m] + kwh[m]
            if tot > SAFE_BUFFER:
                cost += 50.0 + (tot - SAFE_BUFFER) * 10.0
        cost += abs((units['M1'] + kwh['M1']) - (units['M2'] + kwh['M2'])) * 0.05   # imbalance
        return cost

    def run(self, apps, units, forecast, min_hour=0):
        rng = self.rng
        hours = []
        for a in apps:
            hs = [h for h in a.allowed if h >= min_hour and h + a.dur <= 24]
            if not hs:
                hs = [min(max(min_hour, 0), 24 - a.dur)]
            hours.append(hs)

        def cost(ind):
            return self.cost_of(ind, apps, units, forecast)

        def rand_ind():
            return [(rng.choice(hs), rng.choice(METERS)) for hs in hours]

        pop = [rand_ind() for _ in range(self.pop)]
        hist = []
        for _ in range(self.gens):
            scored = sorted(pop, key=cost)
            hist.append(1.0 / (1.0 + cost(scored[0])))
            nxt = [list(x) for x in scored[:2]]                  # elitism
            while len(nxt) < self.pop:
                p1 = min(rng.sample(scored, 3), key=cost)        # tournament selection
                p2 = min(rng.sample(scored, 3), key=cost)
                if rng.random() < 0.85 and len(p1) > 1:          # single-point crossover
                    cut = rng.randint(1, len(p1) - 1)
                    child = list(p1[:cut]) + list(p2[cut:])
                else:
                    child = list(p1)
                for i, (s, m) in enumerate(child):               # mutation
                    if rng.random() < 0.15:
                        s = rng.choice(hours[i])
                    if rng.random() < 0.15:
                        m = rng.choice(METERS)
                    child[i] = (s, m)
                nxt.append(child)
            pop = nxt
        best = min(pop, key=cost)
        return best, hist, cost(best)


# --------------------------------------------------------------------------- the system
class HomeEnergySystem:
    def __init__(self, seed=11, base_temp=29.0, auto_routine=True):
        self.seed = seed
        self.base_temp = base_temp
        self.auto_routine = auto_routine
        self.managed = True      # False = no slab-budget control (used to generate ML data)
        self.reset()

    # ----------------------------------------------------------------- setup
    def reset(self):
        self.zones = [Zone(i, *spec) for i, spec in enumerate(ZONE_SPECS)]
        self.apps = make_appliances()
        self.csp = MeterCSP()
        self.ga = ScheduleGA(seed=self.seed)
        self.units = {'M1': 0.0, 'M2': 0.0}
        self.base_units = 0.0
        self.t_abs = START_MIN
        self.day = 0
        self.hour_f = START_MIN / 60.0
        self.finished = False
        self.ats = 'M1'
        self.ats_changed_t = -999
        self.critical = False
        self.critical_prev = False
        self.pressure_now = 0.0
        self.peak = False
        self.t_out = self.outdoor(self.hour_f)
        self.last_utils = {'OFF': 0.0, 'COMFORT': 0.0, 'ECO': 0.0}
        self.events = []
        self.seq = 0
        self.history = []
        self.forecast = [1.2] * 24
        self.kw_total = 0.0
        self.house_kw = 0.0
        self.kw_m = {'M1': 0.0, 'M2': 0.0}
        self.cost = 0.0
        self.base_cost = 0.0
        self.peak_kwh = 0.0
        self.comfort_sum = 0.0
        self.comfort_n = 0
        self.comfort_now = 1.0
        self.ga_hist = []
        self.ga_cost = 0.0
        self.ga_runs = 0
        self.prev_status = {'M1': 'OK', 'M2': 'OK'}
        for z in self.zones:
            z.temp = self.t_out - 1.5
        self.log('SYSTEM', 'EnergyAI started - billing month, Day 1',
                 'Dual meters at 0 kWh; slab limit 200 kWh, CSP safety buffer 185 kWh')
        self._new_day(min_hour=int(self.hour_f) + 1)
        self._cycle(0.0, False)

    # ----------------------------------------------------------------- helpers
    def outdoor(self, h):
        return self.base_temp + 6.0 * math.cos((h - 15.0) * math.pi / 12.0)

    def clock(self):
        m = self.t_abs % 1440
        return "D%d %02d:%02d" % (self.day + 1, m // 60, m % 60)

    def log(self, cat, text, why=''):
        self.seq += 1
        self.events.append((self.seq, self.clock(), cat, text, why))
        if len(self.events) > 400:
            self.events = self.events[-300:]

    @staticmethod
    def _names(lst, n=3):
        if len(lst) <= n:
            return ', '.join(lst)
        return ', '.join(lst[:n]) + ' +%d more' % (len(lst) - n)

    def meter_status(self, m):
        u = self.units[m]
        if u >= SLAB_LIMIT:
            return 'BREACH'
        if u >= SAFE_BUFFER:
            return 'CRITICAL'
        if u >= WARN_LEVEL:
            return 'WARN'
        return 'OK'

    def pressure(self):
        """How tight is the unit budget (0 = relaxed, 1 = critical)."""
        if not self.managed:
            return 0.0
        if self.critical:
            return 1.0
        u = min(self.units.values())
        p1 = clamp((u - 125.0) / (SAFE_BUFFER - 125.0), 0, 1)
        elapsed = (self.t_abs - START_MIN) / 1440.0
        p2 = 0.0
        if elapsed >= 3.0:
            proj = sum(self.units.values()) / elapsed * MONTH_DAYS
            budget = 2 * SAFE_BUFFER * 0.95
            p2 = clamp((proj - 0.85 * budget) / (0.20 * budget), 0, 1)
        return max(p1, p2)

    def projected_month(self):
        elapsed = (self.t_abs - START_MIN) / 1440.0
        if elapsed < 0.5:
            return sum(self.units.values())
        return sum(self.units.values()) / elapsed * MONTH_DAYS

    def alert_text(self):
        worst = max(METERS, key=lambda m: self.units[m])
        st = self.meter_status(worst)
        u = self.units[worst]
        if self.critical:
            return 2, "CRITICAL: both meters inside the %d kWh buffer - emergency shedding" % SAFE_BUFFER
        if st == 'BREACH':
            return 3, "SLAB BREACH: %s reached %.1f kWh (limit %d)" % (worst, u, SLAB_LIMIT)
        if st == 'CRITICAL':
            return 2, "%s at %.1f kWh - pruned from CSP domain, load moved to the other meter" % (worst, u)
        if st == 'WARN':
            return 1, "%s at %.1f kWh - approaching the %d kWh buffer" % (worst, u, SAFE_BUFFER)
        return 0, ""

    # ----------------------------------------------------------------- daily scheduling (GA)
    def _new_day(self, min_hour=0):
        for a in self.apps:
            a.done_min = 0
            a.manual = False
            a.need = (self.day % a.period) == a.offset
            a.state = 'SCHEDULED' if a.need else 'IDLE'
            a.start = None
            a.why = ''
        self.run_ga(min_hour, 'new day')

    def run_ga(self, min_hour=0, reason='manual re-optimise'):
        pending = [a for a in self.apps if a.need and a.done_min < a.dur * 60 and not a.manual]
        if not pending:
            self.log('GA', 'No flexible appliance needs scheduling (%s)' % reason)
            return
        best, hist, cost = self.ga.run(pending, self.units, self.forecast, min_hour)
        for a, (s, m) in zip(pending, best):
            a.start, a.meter = s, m
        self.ga_hist = hist
        self.ga_cost = cost
        self.ga_runs += 1
        txt = ' | '.join('%s %02d:00 -> %s' % (a.name.split()[0], a.start, a.meter) for a in pending)
        self.log('GA', 'Schedule evolved (%d gens): %s' % (len(hist), txt),
                 'Fitness %.3f: penalises peak hours 18:00-22:00, overlapping loads, slab violations and meter imbalance (%s)'
                 % (hist[-1], reason))

    # ----------------------------------------------------------------- user actions
    def toggle_occupancy(self, z):
        z.occupied = not z.occupied
        z.override_until = self.t_abs + 180
        self.log('SENSOR', '%s -> %s' % (z.name, 'occupied' if z.occupied else 'vacant'),
                 'Manual click on the plan (routine paused for this room for 3 h)')
        self._cycle(0.0, False)

    def request_manual(self, name):
        for a in self.apps:
            if a.name == name:
                a.need = True
                a.manual = True
                a.done_min = 0
                self.log('USER', '%s: run-now requested' % a.name,
                         'The agent will still pause it in peak hours or when the unit budget is tight')
        self._cycle(0.0, False)

    # ----------------------------------------------------------------- agent internals
    def _routine(self, z):
        h = self.hour_f
        return any(a <= h < b for a, b in ROUTINE.get(z.name, []))

    def _ac_kw(self, z, t_out):
        if z.ac_mode == 'OFF':
            return 0.0
        sp = SETPOINT[z.ac_mode]
        pull = min(0.35, 0.12 * max(0.0, z.temp - sp - 1.0))
        return ac_power(t_out, sp) + pull

    def _house_kw(self, t_out):
        kw = BASE_KW
        for z in self.zones:
            if z.light:
                kw += z.light_kw
            if z.has_ac:
                kw += self._ac_kw(z, t_out)
        return kw

    def _ac_utils(self, t_out, hour, p):
        res = {}
        for opt in ('OFF', 'COMFORT', 'ECO'):
            if opt == 'OFF':
                comfort = clamp((29.0 - t_out) / 3.5, 0, 1) * 0.95
                pw = 0.0
            else:
                pw = ac_power(t_out, SETPOINT[opt])
                comfort = 1.0 if opt == 'COMFORT' else 0.9
            res[opt] = comfort - 0.6 * pw * tariff(hour) - 3.0 * p * p * pw
        return res

    @staticmethod
    def _mode_label(m):
        return {'OFF': 'AC OFF', 'COMFORT': 'Comfort 24C', 'ECO': 'Eco 26C'}[m]

    def _baseline_kw(self, t_out, hour):
        kw = BASE_KW
        for z in self.zones:
            if z.occupied:
                kw += z.light_kw
                if z.has_ac and t_out > 25.5:
                    kw += ac_power(t_out, 24)
        for a in self.apps:
            if a.need and 19 <= hour < 19 + a.dur:
                kw += a.kw
        return kw

    def _decide_appliances(self, hour, p):
        running = []
        for a in self.apps:
            prev = a.state
            remaining = a.dur * 60 - a.done_min
            if remaining <= 0:
                a.state, a.why = 'DONE', 'cycle complete'
            else:
                want = a.manual or (a.need and a.start is not None and hour >= a.start)
                if not want:
                    a.state = 'SCHEDULED' if a.need else 'IDLE'
                    a.why = ''
                elif is_peak(hour):
                    a.state = 'PAUSED'
                    a.why = 'peak tariff x%.1f (18:00-22:00)' % PEAK_MULT
                elif self.critical or (p > 0.75 and a.name != 'Water Pump'):
                    a.state = 'PAUSED'
                    a.why = 'unit budget tight (pressure %d%%)' % int(p * 100)
                else:
                    a.state = 'RUNNING'
                    a.why = 'manual request' if a.manual else 'GA slot reached'
            if a.state == 'RUNNING':
                running.append(a)
            if a.state != prev and prev != 'SCHEDULED' or (a.state != prev and a.state == 'RUNNING'):
                if a.state == 'RUNNING':
                    self.log('APPLIANCE', '%s -> RUNNING' % a.name,
                             '%s; off-peak and unit budget OK; feeder meter chosen by CSP' % a.why)
                elif a.state == 'PAUSED':
                    self.log('APPLIANCE', '%s -> PAUSED' % a.name, 'Flexible load deferred: ' + a.why)
                elif a.state == 'DONE':
                    self.log('APPLIANCE', '%s finished its cycle' % a.name, 'Required run-time completed')
            elif a.state == 'PAUSED' and prev == 'SCHEDULED':
                self.log('APPLIANCE', '%s -> PAUSED' % a.name, 'Flexible load deferred: ' + a.why)
        return running

    def _comfort(self):
        vals = []
        for z in self.zones:
            if z.has_ac and z.occupied:
                d = max(0.0, z.temp - 26.5)          # only heat discomfort counts
                vals.append(max(0.0, 1.0 - d / 6.0))
        return (sum(vals) / len(vals)) if vals else None

    # ----------------------------------------------------------------- one decision cycle
    def _cycle(self, dt, commit):
        hour = int(self.hour_f)
        t_out = self.outdoor(self.hour_f)
        self.t_out = t_out
        dark = self.hour_f < 6 or self.hour_f >= 18
        self.peak = is_peak(hour)

        self.critical_prev = self.critical
        self.critical = self.managed and min(self.units.values()) >= SAFE_BUFFER
        if self.critical and not self.critical_prev:
            self.log('CSP', 'Domain wipe-out: M1 and M2 are both >= %d kWh' % SAFE_BUFFER,
                     'Forward checking pruned every value of Main_House_Supply -> emergency load shedding')

        if self.auto_routine:
            for z in self.zones:
                if self.t_abs >= z.override_until:
                    z.occupied = self._routine(z)

        p = self.pressure()
        self.pressure_now = p

        # ---- lighting (utility agent: comfort value vs wasted energy)
        on, off_vac, off_day = [], [], []
        for z in self.zones:
            if z.exterior:
                want = z.occupied and dark
            else:
                want = z.occupied and (dark or z.windowless)
            if want != z.light:
                z.light = want
                if want:
                    on.append(z.name)
                elif not z.occupied:
                    off_vac.append(z.name)
                else:
                    off_day.append(z.name)
        if on:
            self.log('LIGHT', 'Lights ON: ' + self._names(on),
                     'Occupancy sensor = occupied and ambient light low / windowless room')
        if off_vac:
            self.log('LIGHT', 'Lights OFF: ' + self._names(off_vac),
                     'Occupancy sensor = vacant, so lighting has zero comfort value')
        if off_day:
            self.log('LIGHT', 'Lights OFF: ' + self._names(off_day),
                     'Daylight is sufficient, no need to pay for lighting')

        # ---- air conditioning (utility-based choice per room)
        utils = self._ac_utils(t_out, hour, p)
        self.last_utils = utils
        best = max(utils, key=utils.get)
        groups = {}
        for z in self.zones:
            if not z.has_ac:
                continue
            if not z.occupied:
                new, key = 'OFF', 'vacant'
            else:
                new, key = best, 'opt'
                if utils[best] - utils[z.ac_mode] < 0.02:
                    new = z.ac_mode
            if new != z.ac_mode:
                groups.setdefault((new, key), []).append(z.name)
                z.ac_mode = new
        for (new, key), names in groups.items():
            if key == 'vacant':
                why = 'Occupancy sensor = vacant, comfort value 0 so cooling cost is avoided'
            else:
                ctx = []
                if self.peak:
                    ctx.append('peak tariff x%.1f' % PEAK_MULT)
                if p > 0.2:
                    ctx.append('slab pressure %d%%' % int(p * 100))
                ctx.append('outdoor %.0fC' % t_out)
                why = 'U(OFF)=%.2f  U(24C)=%.2f  U(26C)=%.2f -> best action; %s' % (
                    utils['OFF'], utils['COMFORT'], utils['ECO'], ', '.join(ctx))
            self.log('AC', '%s -> %s' % (self._names(names), self._mode_label(new)), why)

        # ---- load shedding when the 6.5 kW per-meter limit would be violated
        shed = []
        prio = {'bed': 3, 'living': 2, 'sitting': 2, 'barsati': 1}
        guard = 0
        while self._house_kw(t_out) > MAX_KW and guard < 40:
            guard += 1
            cand = [z for z in self.zones if z.has_ac and z.ac_mode != 'OFF']
            if not cand:
                break
            z = min(cand, key=lambda q: (prio.get(q.kind, 1), -self._ac_kw(q, t_out)))
            z.ac_mode = 'ECO' if z.ac_mode == 'COMFORT' else 'OFF'
            shed.append(z.name)
        if shed:
            self.log('SHED', 'Load shedding: ' + self._names(shed),
                     'House load would exceed the %.1f kW per-meter constraint; lowest-priority rooms reduced first' % MAX_KW)

        # ---- flexible appliances
        running = self._decide_appliances(hour, p)

        # ---- CSP: assign a meter to every active load
        house_kw = self._house_kw(t_out)
        loads = {'Main_House_Supply': house_kw}
        prefs = {}
        for a in running:
            loads[a.name] = a.kw
            prefs[a.name] = a.meter
        assign = self.csp.solve(loads, prefs, self.units, self.ats)
        if assign is None:
            low = min(METERS, key=lambda m: self.units[m])
            if abs(self.units['M1'] - self.units['M2']) < 6.0:
                low = self.ats
            assign = {v: low for v in loads}
            self.csp.failed = True
        else:
            self.csp.failed = False
        new_ats = assign['Main_House_Supply']
        if new_ats != self.ats:
            old = self.ats
            if old in self.csp.pruned:
                why = 'Forward checking pruned %s: %.1f kWh >= %d kWh safety buffer (hard limit %d)' % (
                    old, self.units[old], SAFE_BUFFER, SLAB_LIMIT)
            else:
                why = 'Balancing: %s = %.1f kWh vs %s = %.1f kWh (gap > 6 kWh), keeping both below %d' % (
                    old, self.units[old], new_ats, self.units[new_ats], SLAB_LIMIT)
            self.log('ATS', 'Transfer switch: %s -> %s' % (old, new_ats), why)
            self.ats = new_ats
            self.ats_changed_t = self.t_abs
        self.house_kw = house_kw
        for z in self.zones:
            z.ac_kw = self._ac_kw(z, t_out)

        if not commit or dt <= 0:
            return

        # ---- integrate energy
        kw_m = {'M1': 0.0, 'M2': 0.0}
        kw_m[assign['Main_House_Supply']] += house_kw
        for a in running:
            a.assigned = assign[a.name]
            kw_m[a.assigned] += a.kw
            a.done_min += STEP_MIN
        self.kw_m = kw_m
        kw_total = kw_m['M1'] + kw_m['M2']
        self.kw_total = kw_total
        for m in METERS:
            self.units[m] += kw_m[m] * dt
        self.cost += kw_total * dt * RATE * tariff(hour)
        if self.peak:
            self.peak_kwh += kw_total * dt
        base_kw = self._baseline_kw(t_out, hour)
        self.base_units += base_kw * dt
        self.base_cost += base_kw * dt * RATE * tariff(hour)
        self.forecast[hour] = 0.9 * self.forecast[hour] + 0.1 * house_kw

        # ---- thermal model
        for z in self.zones:
            if not z.has_ac:
                continue
            if z.ac_mode != 'OFF':
                target, k = SETPOINT[z.ac_mode], 0.25
            else:
                target, k = t_out - 1.5 + (1.5 if z.kind == 'barsati' else 0.0), 0.08
            z.temp += (target - z.temp) * k
        c = self._comfort()
        if c is not None:
            self.comfort_now = c
            self.comfort_sum += c
            self.comfort_n += 1

        # ---- slab alerts
        rank = {'OK': 0, 'WARN': 1, 'CRITICAL': 2, 'BREACH': 3}
        for m in METERS:
            st = self.meter_status(m)
            if rank[st] > rank[self.prev_status[m]]:
                msg = {'WARN': 'Slab warning', 'CRITICAL': 'Slab critical', 'BREACH': 'SLAB BREACH'}[st]
                self.log('SLAB', '%s: %s at %.1f kWh' % (msg, m, self.units[m]),
                         'Thresholds: warn %d, safety buffer %d (CSP prunes meter), hard limit %d kWh'
                         % (WARN_LEVEL, SAFE_BUFFER, SLAB_LIMIT))
            self.prev_status[m] = st

        self.history.append((self.t_abs, kw_total, base_kw, self.peak))
        if len(self.history) > 144:
            self.history = self.history[-144:]

    # ----------------------------------------------------------------- time step
    def step(self):
        if self.finished:
            return
        self.t_abs += STEP_MIN
        day = self.t_abs // 1440
        if day >= MONTH_DAYS:
            self.finished = True
            s = self.summary()
            self.log('SYSTEM', 'Billing month complete',
                     'M1 %.1f kWh, M2 %.1f kWh, no-AI baseline %.1f kWh' % (s['M1'], s['M2'], s['baseline']))
            return
        self.hour_f = (self.t_abs % 1440) / 60.0
        if day != self.day:
            self.day = day
            self.log('SYSTEM', 'Day %d begins' % (day + 1),
                     'Meters: M1 %.1f kWh, M2 %.1f kWh' % (self.units['M1'], self.units['M2']))
            self._new_day()
        self._cycle(STEP_MIN / 60.0, True)

    def summary(self):
        comfort = (self.comfort_sum / self.comfort_n) if self.comfort_n else 1.0
        return {
            'M1': self.units['M1'], 'M2': self.units['M2'],
            'total': self.units['M1'] + self.units['M2'],
            'baseline': self.base_units,
            'saved': self.base_units - sum(self.units.values()),
            'cost': self.cost, 'base_cost': self.base_cost,
            'comfort': comfort, 'peak_kwh': self.peak_kwh,
            'ok': max(self.units.values()) < SLAB_LIMIT,
        }
