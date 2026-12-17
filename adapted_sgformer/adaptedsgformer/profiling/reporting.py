from collections import defaultdict

import numpy as np

def aggregate_flops(flops_by_layer, depth=2):

    result = defaultdict(int)

    for name, flops in flops_by_layer.items():

        parts = name.split(".")

        if name.startswith("backbone.block_dagt."):
            key = ".".join(parts[:3])
        else:
            key = ".".join(parts[:depth])

        result[key or "root"] += flops

    return dict(result)


def compute_statistics(samples):

    keys = sorted({
        key for sample in samples for key in sample
    })

    statistics = {}

    for key in keys:

        values = np.array([sample.get(key, 0) for sample in samples])

        statistics[key] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": int(values.min()),
            "max": int(values.max())
        }

    return statistics

def print_statistics(statistics):

    total = sum(
        values["mean"]
        for values in statistics.values()
    )

    print(
        f"{'Module':<40}"
        f"{'Mean MFLOPs':>15}"
        f"{'Std MFLOPs':>15}"
        f"{'Share':>10}"
    )

    print("-" * 80)

    for name, values in statistics.items():

        mean = values["mean"]
        std = values["std"]

        percentage = 100 * mean / max(total, 1)

        print(
            f"{name:<40}"
            f"{mean / 1e6:>15.4f}"
            f"{std / 1e6:>15.4f}"
            f"{percentage:>9.2f}%"
        )

    print("-" * 80)

    print(
        f"{'Total':<40}"
        f"{total / 1e6:>15.4f}"
    )