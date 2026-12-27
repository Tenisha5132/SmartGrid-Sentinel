# =============================================================================
# digital_twin/ieee14_physics.py
# Physics engine for the IEEE 14-Bus Power System Test Case (case14.m).
#
# Provides:
#   1. Exact parser for MATPOWER v2 `dataset/ieee14/case14.m`
#   2. DC Power Flow solver & WLS State Estimator (34 SCADA measurements:
#      14 bus power injections + 20 branch power flows; 13 phase-angle states)
#   3. Chi-squared Bad Data Detector (BDD) baseline
#   4. Stealthy, physics-valid False Data Injection Attack (FDIA) generator
#      using a = H @ c (guaranteed zero residual increase against WLS BDD)
#   5. Physical branch-flow & bus-isolation safety check for Digital Twin / ARA
# =============================================================================

import os
import re
import numpy as np
from scipy.stats import chi2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CASE14_PATH = os.path.join(BASE_DIR, "dataset", "ieee14", "case14.m")


def _parse_matlab_matrix(text: str, var_name: str) -> np.ndarray:
    pattern = rf"{re.escape(var_name)}\s*=\s*\[(.*?)\];"
    m = re.search(pattern, text, re.DOTALL)
    if not m:
        raise ValueError(f"Could not find matrix '{var_name}' in MATPOWER file.")
    rows = []
    for raw_line in m.group(1).splitlines():
        line = raw_line.split("%", 1)[0].strip().rstrip(";").strip()
        if not line:
            continue
        rows.append([float(tok) for tok in line.split()])
    return np.array(rows, dtype=np.float64)


class IEEE14PhysicsEngine:
    """DC Power Flow, WLS State Estimation, and Stealthy FDIA on IEEE 14-Bus."""

    def __init__(self, case_path: str = DEFAULT_CASE14_PATH, meas_std: float = 0.005):
        if not os.path.exists(case_path):
            raise FileNotFoundError(f"IEEE 14-Bus case file not found: {case_path}")
        with open(case_path, "r", encoding="utf-8") as f:
            txt = f.read()

        m_base = re.search(r"mpc\.baseMVA\s*=\s*([0-9.]+)", txt)
        self.base_mva = float(m_base.group(1)) if m_base else 100.0
        self.bus = _parse_matlab_matrix(txt, "mpc.bus")
        self.gen = _parse_matlab_matrix(txt, "mpc.gen")
        self.branch = _parse_matlab_matrix(txt, "mpc.branch")

        self.n_bus = self.bus.shape[0]       # 14
        self.n_branch = self.branch.shape[0] # 20
        self.meas_std = meas_std

        # Identify slack bus (type == 3)
        slack_rows = np.where(self.bus[:, 1] == 3)[0]
        self.slack_idx = int(slack_rows[0]) if len(slack_rows) > 0 else 0
        self.non_slack = np.array([i for i in range(self.n_bus) if i != self.slack_idx], dtype=int)

        # Build B_bus (n_bus x n_bus) and B_f (n_branch x n_bus)
        self.B_bus = np.zeros((self.n_bus, self.n_bus), dtype=np.float64)
        self.B_f = np.zeros((self.n_branch, self.n_bus), dtype=np.float64)

        for k in range(self.n_branch):
            fb = int(self.branch[k, 0]) - 1
            tb = int(self.branch[k, 1]) - 1
            x = float(self.branch[k, 3])
            tap = float(self.branch[k, 8])
            tap = tap if tap > 0 else 1.0
            status = float(self.branch[k, 10])
            if status == 0 or x == 0:
                continue
            b = 1.0 / (x * tap)
            self.B_f[k, fb] += b
            self.B_f[k, tb] -= b
            self.B_bus[fb, fb] += b
            self.B_bus[tb, tb] += b
            self.B_bus[fb, tb] -= b
            self.B_bus[tb, fb] -= b

        # Reduced matrices excluding slack angle (theta_slack = 0)
        self.B_red = self.B_bus[np.ix_(self.non_slack, self.non_slack)]
        self.H = np.vstack([
            self.B_bus[:, self.non_slack],  # 14 nodal injections
            self.B_f[:, self.non_slack],    # 20 branch power flows
        ])  # shape: (34, 13)

        self.m_meas = self.H.shape[0]       # 34
        self.n_state = self.H.shape[1]      # 13
        self.dof = self.m_meas - self.n_state  # 21

        # WLS gain & projector: K = (H^T H)^-1 H^T (isotropic R = meas_std^2 I)
        HtH_inv = np.linalg.inv(self.H.T @ self.H)
        self.K = HtH_inv @ self.H.T

        # Chi-squared BDD threshold at 99% confidence
        self.bdd_threshold = float(np.sqrt(chi2.ppf(0.99, df=self.dof)) * self.meas_std)

        # Base load & generation (pu)
        self.base_pd_pu = self.bus[:, 2] / self.base_mva
        self.base_pg_pu = np.zeros(self.n_bus, dtype=np.float64)
        for g in self.gen:
            if g[7] > 0:
                self.base_pg_pu[int(g[0]) - 1] += g[1] / self.base_mva

    def solve_dc_power_flow(self, load_scale: float = 1.0, bus_load_jitter: np.ndarray = None) -> tuple:
        """Compute true DC state theta (13,) and noiseless SCADA vector z_clean (34,)."""
        pd_pu = self.base_pd_pu * load_scale
        if bus_load_jitter is not None:
            pd_pu = pd_pu * (1.0 + bus_load_jitter)
        # Scale total non-slack generation proportionally or absorb imbalance at slack
        p_inj = self.base_pg_pu * load_scale - pd_pu
        theta_red = np.linalg.solve(self.B_red, p_inj[self.non_slack])
        z_clean = self.H @ theta_red
        return theta_red, z_clean

    def measure_with_noise(self, z_clean: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return z_clean + rng.normal(0.0, self.meas_std, size=z_clean.shape)

    def estimate_and_bdd(self, z: np.ndarray) -> tuple:
        """Run WLS state estimation and return (theta_hat, residual_l2, bdd_flagged)."""
        theta_hat = self.K @ z
        residual = float(np.linalg.norm(z - self.H @ theta_hat))
        return theta_hat, residual, residual > self.bdd_threshold

    def generate_stealth_fdia(self, z: np.ndarray, rng: np.random.Generator, magnitude: float = 0.08) -> tuple:
        """
        Construct stealthy FDIA vector a = H @ c targeting random state angles c.
        Because a lies in col(H), BDD residual ||(z + a) - H theta_hat_adv||_2 == ||z - H theta_hat||_2.
        """
        c = np.zeros(self.n_state, dtype=np.float64)
        # Perturb 2 to 4 bus angles (e.g., substation load buses)
        k = int(rng.integers(2, 5))
        targets = rng.choice(self.n_state, size=k, replace=False)
        c[targets] = rng.choice([-1.0, 1.0], size=k) * rng.uniform(0.5 * magnitude, 1.5 * magnitude, size=k)
        a = self.H @ c
        return z + a, a, c

    def check_grid_limits(self, z: np.ndarray, max_branch_pu: float = 1.8) -> dict:
        """Evaluate physical branch loading & peak flow from a SCADA vector."""
        branch_flows = np.abs(z[self.n_bus:])
        peak_flow = float(branch_flows.max())
        overloaded = int(np.sum(branch_flows > max_branch_pu))
        return {
            "peak_branch_pu": round(peak_flow, 4),
            "overloaded_branches": overloaded,
            "physically_safe": overloaded == 0,
        }


if __name__ == "__main__":
    eng = IEEE14PhysicsEngine()
    rng = np.random.default_rng(42)
    _, z_clean = eng.solve_dc_power_flow(load_scale=1.15)
    z_noisy = eng.measure_with_noise(z_clean, rng)
    _, r_norm, flag_norm = eng.estimate_and_bdd(z_noisy)

    z_fdia, a, _ = eng.generate_stealth_fdia(z_noisy, rng, magnitude=0.08)
    _, r_fdia, flag_fdia = eng.estimate_and_bdd(z_fdia)
    print(f"IEEE 14-Bus | m={eng.m_meas}, n={eng.n_state}, bdd_thr={eng.bdd_threshold:.4f}")
    print(f"  Normal residual={r_norm:.6f} (BDD flagged={flag_norm})")
    print(f"  FDIA   residual={r_fdia:.6f} (BDD flagged={flag_fdia}, ||a||_2={np.linalg.norm(a):.4f})")
