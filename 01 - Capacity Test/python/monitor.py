"""
Low-level monitor (replaces vmstat): one sample per second of the server
process and of the whole system, written to a CSV file.
"""

import csv
import threading
import time

import psutil


class Monitor(threading.Thread):
    FIELDS = ["t", "proc_cpu_pct", "proc_rss_mb", "proc_threads",
              "sys_cpu_pct", "sys_mem_pct", "net_sent_mb_s"]

    def __init__(self, pid, out_path, interval=1.0):
        super().__init__(daemon=True)
        self.proc = psutil.Process(pid)
        self.out_path = out_path
        self.interval = interval
        self.stop_event = threading.Event()

    def run(self):
        self.proc.cpu_percent(None)
        psutil.cpu_percent(None)
        last_sent = self._lo_sent()
        with open(self.out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.FIELDS)
            while not self.stop_event.wait(self.interval):
                sent = self._lo_sent()
                writer.writerow([
                    round(time.time(), 3),
                    self.proc.cpu_percent(None),
                    round(self.proc.memory_info().rss / 2**20, 1),
                    self.proc.num_threads(),
                    psutil.cpu_percent(None),
                    psutil.virtual_memory().percent,
                    round((sent - last_sent) / 2**20 / self.interval, 2),
                ])
                f.flush()
                last_sent = sent

    @staticmethod
    def _lo_sent():
        # Client and server are on the same machine: the traffic is on loopback
        nics = psutil.net_io_counters(pernic=True)
        return nics["lo0"].bytes_sent if "lo0" in nics else 0

    def stop(self):
        self.stop_event.set()
        self.join()
