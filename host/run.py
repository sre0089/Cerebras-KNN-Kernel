#!/usr/bin/env python3
import argparse
import numpy as np

from reference import ALL_CASES, topk_reference


def load_case(case_name):
    name_map = {
        "baseline": 0,
        "k_eq_1": 1,
        "k_large": 2,
        "uneven": 3,
        "all_equal": 4,
        "duplicates": 5,
    }

    if case_name not in name_map:
        raise ValueError(f"Unknown case: {case_name}")

    return ALL_CASES[name_map[case_name]]()


def results_match(actual, expected, atol=1e-3):
    if len(actual) != len(expected):
        return False

    for (ad, ai), (ed, ei) in zip(actual, expected):
        if ai != ei:
            return False
        if abs(ad - ed) > atol:
            return False

    return True


def run_kernel(D, q, k, name, P):
    from cerebras.sdk.runtime.sdkruntimepybind import (
        SdkRuntime,
        MemcpyDataType,
        MemcpyOrder,
    )

    runner = SdkRuntime(name, suppress_simfab_trace=True)

    D_id = runner.get_id("X")
    q_id = runner.get_id("q")
    out_id = runner.get_id("out")

    N, d = D.shape
    num_pes = P * P
    rows_per_pe = int(np.ceil(N / num_pes))

    padded = np.zeros((num_pes, rows_per_pe, d), dtype=np.float32)
    valid_counts = np.zeros(num_pes, dtype=np.int32)

    for s in range(num_pes):
        start = s * rows_per_pe
        end = min(start + rows_per_pe, N)
        valid = max(0, end - start)

        valid_counts[s] = valid

        if valid > 0:
            padded[s, :valid, :] = D[start:end]

    D_flat = padded.reshape(-1).astype(np.float32)

    # Same query copied to every PE
    q_all = np.tile(q.astype(np.float32), num_pes)

    out = np.zeros(num_pes * k * 2, dtype=np.float32)

    runner.load()
    runner.run()

    runner.memcpy_h2d(
        D_id,
        D_flat,
        0,
        0,
        P,
        P,
        rows_per_pe * d,
        streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR,
        nonblock=False,
    )

    runner.memcpy_h2d(
        q_id,
        q_all,
        0,
        0,
        P,
        P,
        d,
        streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR,
        nonblock=False,
    )

    runner.launch("compute", nonblock=False)

    runner.memcpy_d2h(
        out,
        out_id,
        0,
        0,
        P,
        P,
        k * 2,
        streaming=False,
        data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR,
        nonblock=False,
    )

    runner.stop()

    candidates = []

    for s in range(num_pes):
        base = s * rows_per_pe
        local = out[s * k * 2 : (s + 1) * k * 2]

        for i in range(k):
            dist = float(local[2 * i])
            local_idx = int(local[2 * i + 1])

            if 0 <= local_idx < valid_counts[s]:
                global_idx = base + local_idx
                candidates.append((dist, global_idx))

    candidates.sort(key=lambda pair: (pair[0], pair[1]))

    return candidates[:k]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--case", required=True)
    args = parser.parse_args()

    case = load_case(args.case)

    D = case["D"]
    q = case["q"]
    k = case["K"]
    P = case["P"]

    expected_idx, expected_dist = topk_reference(D, q, k)

    expected = []
    for i in range(k):
        expected.append((float(expected_dist[i]), int(expected_idx[i])))

    actual = run_kernel(D, q, k, args.name, P)

    if not results_match(actual, expected):
        print(f"FAIL: {args.case}")
        print(f"Expected: {expected[:10]}")
        print(f"Actual:   {actual[:10]}")
        raise SystemExit(1)

    print(f"PASS: {args.case}")


if __name__ == "__main__":
    main()