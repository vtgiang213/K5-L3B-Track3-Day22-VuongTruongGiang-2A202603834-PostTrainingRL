"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from collections.abc import Sequence
from math import ceil, comb, isfinite
from random import Random
from statistics import mean


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if (any(type(value) is not int for value in (n, c, k))
            or not 1 <= k <= n or not 0 <= c <= n):
        raise ValueError("Invalid sample count, success count or k")
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if (not all(isinstance(mapping, dict) for mapping in (a, b, families))
            or not a or a.keys() != b.keys() or a.keys() != families.keys()
            or type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("Bootstrap requires aligned tasks and valid iteration settings")
    if any(not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family
           for task_id, family in families.items()):
        raise ValueError("Task IDs and family names must be nonempty strings")
    for scores in (a, b):
        if any(type(score) is not int and (type(score) is not float or not isfinite(score))
               for score in scores.values()):
            raise ValueError("Bootstrap scores must be finite numbers")

    by_family = defaultdict(list)
    for task_id in sorted(a):
        by_family[families[task_id]].append(a[task_id] - b[task_id])
    strata = [by_family[family] for family in sorted(by_family)]
    estimate = mean(delta for stratum in strata for delta in stratum)
    rng = Random(seed)
    replicates = sorted(
        mean(stratum[rng.randrange(len(stratum))] for stratum in strata for _ in stratum)
        for _ in range(iters)
    )
    return estimate, replicates[ceil(0.025 * iters) - 1], replicates[ceil(0.975 * iters) - 1]


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if (not isinstance(rows, list) or not isinstance(k_list, Sequence)
            or isinstance(k_list, (str, bytes, bytearray))
            or any(type(k) is not int or k < 1 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("Expected rows and distinct positive values of k")

    checkpoints = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if (not isinstance(row, dict)
                or any(not isinstance(row.get(key), str) or not row[key]
                       for key in ("checkpoint", "family", "id"))
                or any(type(row.get(key)) is not bool for key in ("greedy", "formatted", "truncated"))
                or any(type(row.get(key)) is not int or row[key] < 0
                       for key in ("sample_idx", "length", "correct"))
                or row["correct"] > 1):
            raise ValueError("Invalid scored completion")
        checkpoints[row["checkpoint"]][row["id"]].append(row)

    def aggregate(tasks):
        samples = [row for task in tasks for row in task]
        greedy = [row for row in samples if row["greedy"]]
        counts = []
        for task in tasks:
            ordinary = [row for row in task if not row["greedy"]]
            counts.append((len(ordinary), sum(row["correct"] for row in ordinary)))
        result = {f"pass_at_{k}": mean(pass_at_k(n, c, k) for n, c in counts) for k in k_list}
        result.update(greedy_accuracy=sum(row["correct"] for row in greedy) / len(greedy),
                      format_rate=sum(row["formatted"] for row in samples) / len(samples),
                      truncation_rate=sum(row["truncated"] for row in samples) / len(samples),
                      mean_length=sum(row["length"] for row in samples) / len(samples))
        return result

    summaries = {}
    for checkpoint, tasks in sorted(checkpoints.items()):
        by_family = defaultdict(list)
        for task in tasks.values():
            greedy_count = sum(row["greedy"] for row in task)
            family = task[0]["family"]
            if (greedy_count != 1 or len(task) < 2
                    or any(k >= len(task) for k in k_list)
                    or any(row["family"] != family for row in task)
                    or len({row["sample_idx"] for row in task}) != len(task)):
                raise ValueError("Each task needs one family and distinct ordinary and greedy samples")
            by_family[family].append(task)
        result = aggregate(list(tasks.values()))
        result["by_family"] = {family: aggregate(tasks) for family, tasks in sorted(by_family.items())}
        summaries[checkpoint] = result
    return summaries
