"""
Shared configuration of the capacity test (server, workload and load steps).
"""

from pathlib import Path

BASE_DIR = Path(__file__).parent
FILES_DIR = BASE_DIR / "files"
RESULTS_DIR = BASE_DIR / "results"

# --- Server -------------------------------------------------------------------
HOST = "127.0.0.1"
PORT = 8080
WORKERS = 4                     # like Apache MaxRequestWorkers: requests in service at once
BANDWIDTH_PER_WORKER = 10e6     # bytes/s sent by each worker (emulated network link)
OVERHEAD_S = 0.002              # fixed per-request processing time (s)

# --- Workload: resources requested (name -> size in bytes) ---------------------
FILES = {
    "file_1KB.dat": 1_000,
    "file_10KB.dat": 10_000,
    "file_100KB.dat": 100_000,
    "file_500KB.dat": 500_000,
    "file_1MB.dat": 1_000_000,
    "file_2MB.dat": 2_000_000,
    "file_5MB.dat": 5_000_000,
}

# --- Load steps (offered load, requests/s, Poisson arrivals) --------------------
RATES = [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48]
STEP_DURATION_S = 30            # duration of each load step
WARMUP_S = 5                    # first seconds of each step discarded in the analysis
PAUSE_S = 3                     # pause between steps, so the queue drains
REPETITIONS = 3                 # independent repetitions of the whole sweep
CLIENT_TIMEOUT_S = 10           # a request slower than this counts as an error
CLIENT_THREADS = 600            # client concurrency: must never be the bottleneck
