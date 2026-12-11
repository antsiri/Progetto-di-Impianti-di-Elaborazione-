"""
Capacity test driver (replaces JMeter).

Starts the server, then for each repetition and each load step generates an
OPEN workload: Poisson arrivals at rate lambda (requests/s), independent of
how fast the server answers. Every request is logged to results/requests.csv,
the server is sampled by the monitor into results/monitor_rep<k>.csv.

Usage:
    uv run python load_test.py           # full test (~20 min)
    uv run python load_test.py --quick   # short check (~1 min)
"""

import argparse
import csv
import http.client
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import config as C
from monitor import Monitor

pending = 0                 # requests sent and not yet completed
pending_lock = threading.Lock()

FIELDS = ["rep", "rate", "t_start", "elapsed_ms", "status", "bytes", "file", "error"]


def one_request(rep, rate, name, writer, lock):
    global pending
    t0 = time.time()
    status, nbytes, error = 0, 0, ""
    try:
        conn = http.client.HTTPConnection(C.HOST, C.PORT, timeout=C.CLIENT_TIMEOUT_S)
        conn.request("GET", f"/files/{name}")
        resp = conn.getresponse()
        nbytes = len(resp.read())
        status = resp.status
        conn.close()
    except Exception as e:
        error = type(e).__name__
    elapsed = (time.time() - t0) * 1000
    with lock:
        writer.writerow([rep, rate, round(t0, 4), round(elapsed, 2),
                         status, nbytes, name, error])
    with pending_lock:
        pending -= 1


def run_step(rep, rate, duration, pool, writer, lock, rng):
    global pending
    names = list(C.FILES)
    t_end = time.time() + duration
    next_t = time.time()
    while True:
        next_t += rng.expovariate(rate)  # exponential inter-arrival times
        if next_t >= t_end:
            break
        time.sleep(max(0.0, next_t - time.time()))
        with pending_lock:
            pending += 1
        pool.submit(one_request, rep, rate, rng.choice(names), writer, lock)


def wait_for_server():
    for _ in range(50):
        try:
            conn = http.client.HTTPConnection(C.HOST, C.PORT, timeout=1)
            conn.request("GET", "/files/file_1KB.dat")
            conn.getresponse().read()
            return
        except OSError:
            time.sleep(0.1)
    sys.exit("Server did not start")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="short run to check everything works")
    args = ap.parse_args()

    rates, duration, reps = C.RATES, C.STEP_DURATION_S, C.REPETITIONS
    if args.quick:
        rates, duration, reps = [5, 40], 8, 1

    C.RESULTS_DIR.mkdir(exist_ok=True)
    server = subprocess.Popen([sys.executable, "server.py"], cwd=C.BASE_DIR)
    try:
        wait_for_server()
        lock = threading.Lock()
        with open(C.RESULTS_DIR / "requests.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            for rep in range(1, reps + 1):
                rng = random.Random(rep)  # reproducible sequence per repetition
                mon = Monitor(server.pid, C.RESULTS_DIR / f"monitor_rep{rep}.csv")
                mon.start()
                with ThreadPoolExecutor(max_workers=C.CLIENT_THREADS) as pool:
                    for rate in rates:
                        print(f"rep {rep}/{reps}  rate {rate:>3} req/s", flush=True)
                        # step boundaries, so the monitor samples can be matched
                        with lock:
                            writer.writerow([rep, rate, round(time.time(), 4), "", "STEP", "", "", ""])
                        run_step(rep, rate, duration, pool, writer, lock, rng)
                        while pending > 0:  # let the queue drain before the next step
                            time.sleep(0.2)
                        time.sleep(C.PAUSE_S)
                mon.stop()
    finally:
        server.terminate()
        server.wait()
    print(f"Done: results in {C.RESULTS_DIR}")


if __name__ == "__main__":
    main()
