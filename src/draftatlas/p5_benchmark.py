"""Benchmark actual local coach calls without exporting match data."""
import argparse
import json
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import board_api, p5_service


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeat",type=int,default=5)
    a = p.parse_args()
    if a.repeat < 1:
        p.error("Positive repeat required")
    with threadpool_limits(limits=1):
        _,times = board_api.tables()
        sid = str(times.index[-1])
        p5_service.prepare.cache_clear()
        start = perf_counter()
        p5_service.prepare(sid)
        cold = (perf_counter()-start)*1000
        result = {"cold_prepare_ms":cold,"modes":{}}
        for mode in ("candidate","prediction","strategy"):
            req = board_api.CoachRequest(match=sid,first="blue",actions=[],mode=mode)
            values = []
            for _ in range(a.repeat):
                start = perf_counter()
                p5_service.plan(req)
                values.append((perf_counter()-start)*1000)
            result["modes"][mode] = dict(median_ms=float(np.median(values)),
                p95_ms=float(np.quantile(values,.95)),n=len(values))
        result["scope"] = "opening ban only; in-process service latency, not browser or HTTP"
        print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
