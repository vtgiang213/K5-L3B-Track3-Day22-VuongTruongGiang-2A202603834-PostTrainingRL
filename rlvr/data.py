"""Split tasks and calibrate offline group sampling."""

from collections import defaultdict, deque
import json
import math
import re

from rlvr.prompting import prompt_hash


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr must be a string")
    tokens = iter(re.finditer(r"[0-9]+|\S", expr))
    current = next(tokens, None)

    def advance():
        nonlocal current
        previous = current
        current = next(tokens, None)
        return previous

    def atom():
        if current is None:
            raise ValueError("Expected an integer or parenthesized expression")
        token = advance()
        if token.group() == "(":
            value = binary(0)
            if current is None or advance().group() != ")":
                raise ValueError("Missing closing parenthesis")
            return value
        negative = token.group() == "-"
        if negative:
            if current is None or token.end() != current.start():
                raise ValueError("A unary minus must immediately precede an integer")
            token = advance()
        if not re.fullmatch(r"[0-9]+", token.group()):
            raise ValueError("Expected an ASCII decimal integer")
        digits = token.group().lstrip("0") or "0"
        return "-" + digits if negative and digits != "0" else digits

    precedence = {"+": 1, "-": 1, "*": 2}

    def binary(minimum):
        left = atom()
        while current is not None:
            operator = current.group()
            priority = precedence.get(operator, 0)
            if not priority or priority < minimum:
                break
            advance()
            right = binary(priority + 1)
            if operator in ("+", "*") and right < left:
                left, right = right, left
            left = f"({left}{operator}{right})"
        return left

    result = binary(0)
    if current is not None:
        raise ValueError("Unexpected token after expression")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list) or not isinstance(heldout_families, tuple) or any(
        not isinstance(family, str) or not family for family in heldout_families
    ):
        raise ValueError("Invalid rows or held-out families")
    splits = {"train_pool": [], "dev": [], "heldout": []}
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    entries = []
    for row in rows:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key]
            for key in ("id", "family", "expr", "split")
        ):
            raise ValueError("Each task needs an ID, family, expression and split")
        split = "heldout" if row["family"] in heldout_families else row["split"]
        if row["split"] not in splits or (split == "heldout" and row["family"] not in heldout_families):
            raise ValueError("Invalid split for task family")
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or any(
            not isinstance(message, dict) or not isinstance(message.get("role"), str)
            or not isinstance(message.get("content"), str) for message in prompt
        ):
            raise ValueError("Prompt must be a list of messages")
        try:
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
            prompt_digest = prompt_hash(prompt)
        except (TypeError, UnicodeError) as error:
            raise ValueError("Task must be JSON serializable") from error
        entries.append((row["id"], priority[split], canonical, split, prompt_digest,
                        expr_fingerprint(row["expr"]), row))

    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for task_id, _, _, split, digest, fingerprint, row in sorted(entries, key=lambda entry: entry[:3]):
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_exprs:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_exprs.add(fingerprint)
        splits[split].append(row)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if type(p) not in (int, float) or not 0 <= p <= 1 or type(G) is not int or G < 1:
        raise ValueError("Expected a probability and a positive group size")
    return float(p ** G + (1 - p) ** G)


def _validated_passrates(passrates):
    if not isinstance(passrates, list):
        raise ValueError("Expected a list of pass-rate rows")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key] for key in ("id", "family")
        ):
            raise ValueError("Each pass rate needs an ID and family")
        count, samples = row.get("c"), row.get("n", 8)
        if (type(count) is not int or not 0 <= count <= 8 or type(samples) is not int
                or samples != 8 or row["id"] in by_id):
            raise ValueError("Expected one record of eight samples per ID")
        by_id[row["id"]] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if (any(type(value) is not int for value in (n, lo, hi)) or n < 0
            or not 0 <= lo <= hi <= 8 or type(per_family) is not bool):
        raise ValueError("Invalid selection parameters")
    by_id = _validated_passrates(passrates)
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Not enough eligible tasks")
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family = defaultdict(deque)
    for row in eligible:
        by_family[row["family"]].append(row["id"])
    queues = deque(by_family[name] for name in sorted(by_family))
    selected = []
    for _ in range(n):
        queue = queues.popleft()
        selected.append(queue.popleft())
        if queue:
            queues.append(queue)
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    by_id = _validated_passrates(passrates)
    if type(G) is not int or G < 1 or not isinstance(ids, list):
        raise ValueError("Invalid group size or ID list")
    if any(not isinstance(task_id, str) or task_id not in by_id for task_id in ids):
        raise ValueError("Unknown calibration ID")
    if len(set(ids)) != len(ids):
        raise ValueError("Calibration IDs must be unique")
    if not ids:
        return 0.0
    return math.fsum(zero_std_prob(by_id[task_id]["c"] / 8, G) for task_id in ids) / len(ids)
