"""Measured descriptions of the eleven materials tested on the robot.

K (Pa s^n), tau_y (Pa) and n: Herschel-Bulkley fit to the logarithm of the steady-shear stress, tau_y >= 0,
0.05 <= n <= 2, 0.1-100 1/s (corn starch suspension: 0.1-7.85 1/s, below its discontinuous shear thickening).
Water uses standard values. rho (kg/m^3): mean of weighed mass over known volume.
slip_length (m): posterior median of the pouring-probe inference on the 1/128-m grid (220-mL fill, uniform prior
on [0, 0.1] m); slip_interval is its 95% interval. Where the probe does not identify the slip, slip_length = 0
(no slip) and the interval is (0, 0.1). Source data: data/01_materials.
"""

CALIBRATION_ID = "measured"
SOURCE_DIR = "data/01_materials/rheometry"
DENSITY_SOURCE = "data/01_materials/density"
FIT_METHOD = "least squares on log(stress); tau_y >= 0, 0.05 <= n <= 2; 0.1-100 1/s (starch 0.1-7.85 1/s)"
DENSITY_METHOD = "arithmetic mean of mass(g)/volume(mL), multiplied by 1000 to kg/m^3"

MEASURED_MATERIALS = {
    "WATER": dict(
        K=0.001, tau_y=0.0, n=1.0, rho=998.0, slip_length=0.0, slip_interval=(0.0, 0.1)),
    "GLYCEROL_WATER_85": dict(
        K=0.10869687222387249, tau_y=0.020049047241170088, n=0.9960332288268896, rho=1194.6666666666667, slip_length=0.0, slip_interval=(0.0, 0.1)),
    "GLUCOSE_SYRUP": dict(
        K=22.149479092526413, tau_y=0.1254814761730804, n=1.0085087358078468, rho=1420.5333333333335, slip_length=0.0033, slip_interval=(0.002, 0.0069)),
    "HONEY": dict(
        K=5.802516972267564, tau_y=0.0, n=0.9965312089099204, rho=1497.667, slip_length=0.00082, slip_interval=(7.5e-05, 0.0029)),
    "XANTHAN_0P1": dict(
        K=0.1262912469329056, tau_y=0.0, n=0.4965959629056127, rho=975.1666, slip_length=0.0, slip_interval=(0.0, 0.1)),
    "XANTHAN_0P5": dict(
        K=4.050473002758113, tau_y=0.0, n=0.16442351070189348, rho=975.1666, slip_length=0.0, slip_interval=(0.0, 0.1)),
    "CARBOPOL_0P1": dict(
        K=9.38197961979846, tau_y=0.0, n=0.29899724970405794, rho=997.2777777777777, slip_length=0.066, slip_interval=(0.02, 0.098)),
    "KETCHUP": dict(
        K=7.88460178662426, tau_y=20.233254973442744, n=0.5213767012023172, rho=1110.888888888889, slip_length=0.0, slip_interval=(0.0, 0.1)),
    "MAYONNAISE": dict(
        K=27.075211555354855, tau_y=7.383897383876054, n=0.3433369895128989, rho=849.5205550057727, slip_length=0.0, slip_interval=(0.0, 0.1)),
    "HAND_SANITIZER_GEL": dict(
        K=26.58527845756414, tau_y=36.62243411938522, n=0.3465686198555218, rho=969.0714285714286, slip_length=0.0, slip_interval=(0.0, 0.1)),
    "WHEAT_STARCH_35": dict(
        K=0.006039328580440221, tau_y=0.004560673889375227, n=1.1017137877645495, rho=1104.888, slip_length=0.0, slip_interval=(0.0, 0.1)),
}
MISSING_DENSITY = tuple(sym for sym, m in MEASURED_MATERIALS.items() if m["rho"] is None)
MISSING_SLIP_LENGTH = tuple(sym for sym, m in MEASURED_MATERIALS.items() if m["slip_length"] is None)


def register_measured_materials(namespace, skip=()):
    """把实测 HB 参数和密度写入 :mod:`rheo.macros` 的材料表（``skip`` 中的符号不写入）。"""
    for symbol, m in MEASURED_MATERIALS.items():
        if symbol in skip:
            continue
        material_id = namespace[symbol]
        namespace["MU"][material_id] = m["K"]
        namespace["YIELD_STRESS"][material_id] = m["tau_y"]
        namespace["FLOW_INDEX"][material_id] = m["n"]
        if m["rho"] is not None:
            namespace["RHO"][material_id] = m["rho"]
        if m["slip_length"] is not None:
            namespace["SLIP_LENGTH"][material_id] = m["slip_length"]
