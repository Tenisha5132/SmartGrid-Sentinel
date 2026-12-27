# =============================================================================
# config/settings.py
# Central configuration for the SmartGrid Sentinel FL project.
# Supports:
#   - HAI 21.03 ICS dataset (79 physical features, binary Normal/Attack + P1-P3)
#   - CIC-IDS-2017 network dataset (77 numerical features, 15 traffic classes)
#   - US ISO (NYISO, CAISO, PJM) + IEEE 14-Bus physics-coupled grid telemetry
# =============================================================================

import os

# ── Project Root ──────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR   = os.path.join(BASE_DIR, "dataset")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed_data")
RESULTS_DIR   = os.path.join(BASE_DIR, "results")
LOGS_DIR      = os.path.join(BASE_DIR, "logs")
MODELS_DIR    = os.path.join(BASE_DIR, "models", "saved")

for _dir in [DATASET_DIR, PROCESSED_DIR, RESULTS_DIR, LOGS_DIR, MODELS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ── Dataset: CIC-IDS-2017 (used for the digest — do not change) ─────────────
# The 8 official daily CSVs from the University of New Brunswick's CIC-IDS-2017
# release (~844 MB total). This project does NOT auto-download them: the
# official distribution requires a request form, and no automated mirror is
# used here to avoid distributing the dataset outside its license terms.
CIC_DATASET_DIR   = os.path.join(DATASET_DIR, "cicids2017")
CIC_EXTRACTED_DIR = os.path.join(DATASET_DIR, "MachineLearningCSV", "MachineLearningCVE")
ISO_DIR           = os.path.join(DATASET_DIR, "iso")
ISO_PROCESSED_DIR = os.path.join(PROCESSED_DIR, "iso")
IEEE14_CASE_PATH  = os.path.join(DATASET_DIR, "ieee14", "case14.m")
FL_GLOBAL_PATH    = os.path.join(MODELS_DIR, "fl_global.pt")

# ── Dataset: HAI (used for the full paper) ───────────────────────────────────
# HIL-based Augmented ICS Security Dataset (github.com/icsdataset/hai).
# Real physical-process sensor data from a testbed emulating steam-turbine
# and pumped-storage power generation (boiler P1 / turbine P2 / water
# treatment P3, coupled via a HIL simulator P4). Freely downloadable, no
# license-request wait — see preprocessing/preprocess_hai.py.
#
# IMPORTANT DESIGN NOTE: HAI's official train1/2/3.csv files are pure-normal
# operation only (designed for unsupervised/semi-supervised anomaly
# detection). To keep this project's *supervised* classification approach
# unchanged, we instead use the 5 official *test* files (test1..test5.csv),
# which do contain real labeled attack windows, as our labeled corpus, and
# perform our own stratified train/test split and client partition on them.
HAI_DIR = os.path.join(DATASET_DIR, "hai-21.03")
HAI_LABELED_FILES = ["test1.csv", "test2.csv", "test3.csv", "test4.csv", "test5.csv"]
# Non-IID 10-client assignment across HAI capture files (each segment has
# distinct physical process dynamics and both train & test attack windows).
HAI_CLIENT_SEGMENTS = {
    "client_1":  ("test1.csv", 0, 26000),
    "client_2":  ("test2.csv", 0, 39600),
    "client_3":  ("test2.csv", 39600, 79200),
    "client_4":  ("test2.csv", 79200, 118801),
    "client_5":  ("test3.csv", 0, 78000),
    "client_6":  ("test3.csv", 78000, 108001),
    "client_7":  ("test4.csv", 0, 39601),
    "client_8":  ("test5.csv", 0, 32000),
    "client_9":  ("test5.csv", 32000, 64000),
    "client_10": ("test5.csv", 64000, 92401),
}
HAI_LABEL_COLS = ["attack", "attack_P1", "attack_P2", "attack_P3"]
HAI_DROP_COLS = ["time"]

# ── Active dataset switch ─────────────────────────────────────────────────────
# "HAI" for the full paper (current default), "CICIDS" for the digest.
ACTIVE_DATASET = "HAI"

NUM_CLIENTS = 10  # 10 non-IID smart-grid clients

if ACTIVE_DATASET == "HAI":
    NUM_FEATURES = 79
    NUM_CLASSES = 2
    CLASS_NAMES = {0: "Normal", 1: "Attack"}
    NORMAL_LABEL_NAME = "Normal"
else:
    # 15 traffic classes exactly as in the report / CIC-IDS-2017 official labels
    CIC_LABEL_MAP = {
        "BENIGN": 0,
        "DDoS": 1,
        "DoS Hulk": 2,
        "DoS GoldenEye": 3,
        "DoS slowloris": 4,
        "DoS Slowhttptest": 5,
        "PortScan": 6,
        "FTP-Patator": 7,
        "SSH-Patator": 8,
        "Bot": 9,
        "Web Attack \x96 Brute Force": 10,
        "Web Attack - Brute Force": 10,
        "Web Attack \x96 XSS": 11,
        "Web Attack - XSS": 11,
        "Web Attack \x96 Sql Injection": 12,
        "Web Attack - Sql Injection": 12,
        "Infiltration": 13,
        "Heartbleed": 14,
    }
    CLASS_NAMES = {
        0: "BENIGN", 1: "DDoS", 2: "DoS Hulk", 3: "DoS GoldenEye",
        4: "DoS Slowloris", 5: "DoS Slowhttptest", 6: "PortScan",
        7: "FTP-Patator", 8: "SSH-Patator", 9: "Bot",
        10: "Web Attack - Brute Force", 11: "Web Attack - XSS",
        12: "Web Attack - SQL Injection", 13: "Infiltration", 14: "Heartbleed",
    }
    NUM_FEATURES = 77
    NUM_CLASSES = 15
    NORMAL_LABEL_NAME = "BENIGN"
    # Raw CIC-IDS-2017 CSVs have 78 feature columns + Label = 79 columns/row.
    # One column ("Fwd Header Length.1") is an exact duplicate and is dropped,
    # giving the 77 unique numerical features the report trains on.
    DROP_DUPLICATE_COLS = ["Fwd Header Length.1"]
    NON_FEATURE_COLS = ["Label"]

# ── Federated Learning ────────────────────────────────────────────────────────
FL_SERVER_ADDRESS  = "127.0.0.1:8080"
FL_ROUNDS          = 10     # communication rounds
FL_MIN_CLIENTS     = 10
FL_MIN_AVAILABLE   = 10
LOCAL_EPOCHS       = 3      # local epochs per client per round
LOCAL_BATCH_SIZE   = 512

# ── Model: 3-layer NN (matches report exactly) ────────────────────────────────
NN_HIDDEN_LAYERS = [64, 32]
NN_DROPOUT       = 0.7
NN_LR            = 5e-3
NN_WEIGHT_DECAY  = 1e-4
NN_EPOCHS        = 2        # centralized baseline epochs — matches report

# ── Digital Twin ──────────────────────────────────────────────────────────────
DT_NUM_TICKS       = 30
DT_FLOWS_PER_TICK  = 15     # per substation -> 150/tick across 10 substations, 4500 total
DT_RISK_K          = 0.3    # dynamic threshold = mean(conf) + K * std(conf)
SUBSTATIONS = [f"SUB-{i}" for i in range(1, NUM_CLIENTS + 1)]
if ACTIVE_DATASET == "HAI":
    DT_INJECTED_EVENTS = [
        {"tick": 10, "substation": "SUB-1", "attack": "Attack"},
        {"tick": 15, "substation": "SUB-4", "attack": "Attack"},
        {"tick": 20, "substation": "SUB-7", "attack": "Attack"},
        {"tick": 25, "substation": "SUB-10", "attack": "Attack"},
    ]
else:
    DT_INJECTED_EVENTS = [
        {"tick": 10, "substation": "SUB-1", "attack": "DDoS"},
        {"tick": 15, "substation": "SUB-4", "attack": "PortScan"},
        {"tick": 20, "substation": "SUB-7", "attack": "DoS Hulk"},
        {"tick": 25, "substation": "SUB-10", "attack": "DDoS"},
    ]

# ── Dashboard ─────────────────────────────────────────────────────────────────
DASHBOARD_PORT     = 8501
DASHBOARD_REFRESH  = 3
