import numpy as np
import pandas as pd

def segment_log_likelihood(cum_defaults, l, r, eps=1e-9):
    """log-likelihood for defaults segment [l,r] inclusive in sorted data"""
    n = r - l + 1
    k = cum_defaults[r] - (cum_defaults[l-1] if l > 0 else 0)
    p = (k + eps) / (n + 2*eps)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return k * np.log(p) + (n - k) * np.log(1 - p), n, k

def best_fico_buckets(fico, default, num_buckets):
    assert len(fico) == len(default)
    order = np.argsort(fico)
    fico_s = fico[order]
    default_s = default[order].astype(int)
    n = len(fico_s)
    cum_def = np.cumsum(default_s)

    dp = np.full((num_buckets+1, n), -np.inf)
    cut = np.zeros((num_buckets+1, n), dtype=int)

    for i in range(n):
        dp[1, i], _, _ = segment_log_likelihood(cum_def, 0, i)

    for b in range(2, num_buckets+1):
        for i in range(b-1, n):
            best_val = -np.inf
            best_k = b-2
            for k in range(b-2, i):
                seg_ll, _, _ = segment_log_likelihood(cum_def, k+1, i)
                cand = dp[b-1, k] + seg_ll
                if cand > best_val:
                    best_val, best_k = cand, k
            dp[b, i] = best_val
            cut[b, i] = best_k

    boundaries = []
    i = n-1
    b = num_buckets
    while b > 0:
        prev = cut[b, i] if b > 1 else -1
        boundaries.append((prev+1, i))
        i = prev
        b -= 1
    boundaries.reverse()

    # bucket stats
    bucket_stats = []
    for bid, (start, end) in enumerate(boundaries):
        seg_defaults = cum_def[end] - (cum_def[start-1] if start>0 else 0)
        seg_n = end - start + 1
        bucket_stats.append((bid, start, end,
                             np.mean(fico_s[start:end+1]),
                             seg_defaults/seg_n,
                             seg_n))
    bucket_stats_sorted = sorted(bucket_stats, key=lambda x: -x[3])
    rating_by_bucket = {bid: rating+1 for rating, (bid, *_ ) in enumerate(bucket_stats_sorted)}

    bucket_id = np.empty(n, dtype=int)
    for bid, (start, end) in enumerate(boundaries):
        bucket_id[start:end+1] = bid
    rating_s = np.array([rating_by_bucket[b] for b in bucket_id])
    df = pd.DataFrame({
        "fico": fico_s,
        "default": default_s,
        "bucket": bucket_id,
        "rating": rating_s
    })

    return df, boundaries, bucket_stats_sorted, order

def expected_loss_for_loan(fico_value, loan_amount, thresholds, bucket_default_rates, recovery_rate=0.1):
    """Use bin thresholds + bucket default rates to estimate PD and expected loss."""
    b = 0
    for i, (lo, hi) in enumerate(thresholds):
        if lo <= fico_value <= hi:
            b = i
            break
    pd_hat = bucket_default_rates[b]
    return pd_hat * loan_amount * (1 - recovery_rate), pd_hat

if __name__ == "__main__":
    data = pd.read_csv("Task 3 and 4_Loan_Data.csv")
    df, boundaries, bucket_stats, order = best_fico_buckets(
        data["fico_score"].to_numpy(),
        data["default"].to_numpy(),
        num_buckets=5
    )

    print("bucket boundaries (fico ranges):")
    for i,(s,e) in enumerate(boundaries):
        print(i, "=>", df["fico"].iloc[s], "-", df["fico"].iloc[e], 
              "default_rate=", bucket_stats[i][4], "n=", bucket_stats[i][5])

    # map back to original row order
    df_orig = pd.DataFrame(index=data.index)
    df_orig["bucket"] = df["bucket"].to_numpy()[np.argsort(order)]
    df_orig["rating"] = df["rating"].to_numpy()[np.argsort(order)]
    df_orig["pd_bucket"] = df_orig["bucket"].map({bid: dr for bid,_,_,_,dr,_ in bucket_stats})
    df_orig["expected_loss"] = df_orig["pd_bucket"] * data["loan_amt_outstanding"] * (1 - 0.1)

    print(df_orig[["bucket","rating","pd_bucket","expected_loss"]].head(10))
    print("A sample expected loss for FICO 700 / loan 100000:",
          expected_loss_for_loan(700, 100000,
                                 [(df["fico"].iloc[s], df["fico"].iloc[e]) for s,e in boundaries],
                                 [s[4] for s in bucket_stats])[0])