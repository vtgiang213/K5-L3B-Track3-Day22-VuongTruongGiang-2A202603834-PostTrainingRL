"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import _is_truncated, _validate_token_ids, parse_final_line, verify_final_line


def _completion_texts(completions):
    if not isinstance(completions, list):
        raise ValueError("Expected a batch of conversational completions")
    texts = []
    for completion in completions:
        if (not isinstance(completion, list) or len(completion) != 1
                or not isinstance(completion[0], dict)
                or not isinstance(completion[0].get("content"), str)):
            raise ValueError("Each completion must contain one message with text content")
        texts.append(completion[0]["content"])
    return texts


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    # Pseudo-code
    # 1. Kiểm tra ba list cùng độ dài và cấu trúc completion -> ValueError.
    # 2. eos = hợp của eos_token_id và eos_token_ids trong kwargs (bỏ None).
    # 3. Với mỗi (completion, ans, ids):
    #        text = completion[0]["content"]
    #        truncated = len(ids) >= max_len và không có EOS nào trong ids
    #        điểm = verify_final_line(text, ans, truncated)
    # 4. return list điểm (float), đúng thứ tự batch.
    texts = _completion_texts(completions)
    if (not isinstance(answer, list) or not isinstance(completion_ids, list)
            or len(texts) != len(answer) or len(texts) != len(completion_ids)):
        raise ValueError("Completion, answer and token ID batches must align")
    max_len = kwargs.get("max_len", 128)
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len must be a positive integer")
    eos = kwargs.get("eos_token_id")
    eos_ids = kwargs.get("eos_token_ids")
    eos_ids = [] if eos_ids is None else eos_ids
    _validate_token_ids(eos_ids)
    if eos is not None:
        _validate_token_ids([eos])
    eos_set = set(eos_ids)
    if eos is not None:
        eos_set.add(eos)
    return [verify_final_line(text, expected, _is_truncated(ids, eos_set, max_len))
            for text, expected, ids in zip(texts, answer, completion_ids)]


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    # Pseudo-code
    # 1. Kiểm tra cấu trúc completion như correctness_reward.
    # 2. Mỗi completion: 0.1 nếu parse_final_line(content) không phải None, ngược lại 0.0
    return [0.1 if parse_final_line(text) is not None else 0.0
            for text in _completion_texts(completions)]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra max_len, cache, token ID -> ValueError.
    # 2. start = max_len - cache
    # 3. Với mỗi list ids, L = len(ids):
    #        L <= start      -> 0.0
    #        start < L < max_len -> giảm tuyến tính từ 0 về -1
    #        L >= max_len    -> -1.0
    if (not isinstance(completion_ids, list) or type(max_len) is not int
            or type(cache) is not int or not 1 <= cache <= max_len):
        raise ValueError("Expected token ID batches and a valid overlong buffer")
    start = max_len - cache
    penalties = []
    for ids in completion_ids:
        _validate_token_ids(ids)
        penalties.append(max(-1.0, min(0.0, (start - len(ids)) / cache)))
    return penalties
