import re
import numpy as np
from third_party.normalizers.english import EnglishTextNormalizer
from opencc import OpenCC

ph = "<ph>"
ph_ch = "placeholdertoken"
ALPHA = 0.5064

def normalize_sentence(
    ref, 
    hyp,
    placeholder=ph,
    normalizer=EnglishTextNormalizer(),
    converter=OpenCC('t2s'),
):
    hyp = converter.convert(hyp)
    ref = converter.convert(ref)
    hyp = hyp.replace(ph, f" {ph_ch} ")
    hyp = normalizer(hyp)
    ref = normalizer(ref)
    ref = tokenize_codeswitch(ref)
    hyp = tokenize_codeswitch(hyp)
    for i in range(len(hyp)):
        if hyp[i] == ph_ch:
            hyp[i] = ph
            
    flag = False
    idx = 0
    while idx < len(hyp):
        if hyp[idx] == placeholder and not flag:
            flag = True
            idx += 1
        elif hyp[idx] == placeholder and flag:
            del hyp[idx]
        else:
            flag = False
            idx += 1
    return ref, hyp

def tokenize_codeswitch(text):
    tokens = []
    i = 0
    while i < len(text):
        if re.match(r'[一-龥]', text[i]):
            tokens.append(text[i])
            i += 1

        elif re.match(r'[a-zA-Z]', text[i]):
            j = i
            while j < len(text) and re.match(r'[a-zA-Z]', text[j]):
                j += 1
            tokens.append(text[i:j])
            i = j

        elif re.match(r'[0-9]', text[i]):
            j = i
            while j < len(text) and re.match(r'[0-9]', text[j]):
                j += 1
            tokens.append(text[i:j])
            i = j

        elif text[i].isspace():
            i += 1

        else:
            tokens.append(text[i])
            i += 1

    return [token for token in tokens if token and len(token) > 0]

def penalty(x, alpha=ALPHA, beta=1):
    return alpha * (x**beta)

def compute_metrics(
    ref: str,
    hyp: str,
    placeholder=ph,
    alpha=ALPHA,
    normalizer=EnglishTextNormalizer(),
    converter=OpenCC('t2s'),
):
    ref, hyp = normalize_sentence(
        ref,
        hyp,
        placeholder,
        normalizer,
        converter,
    )

    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=float)
    path = [[None for _ in range(m + 1)] for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i, 0] = i
        path[i][0] = "D"
    for j in range(1, m + 1):
        dp[0, j] = dp[0, j - 1] + (alpha if hyp[j - 1] == placeholder else 1)
        path[0][j] = "I"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            candidates = []

            # subst / match
            if hyp[j - 1] == placeholder:  # ph subst
                val = dp[0, j - 1] + penalty(i, alpha)
                num = i
                for k in range(1, i):
                    if val > dp[k, j - 1] + penalty(i - k, alpha):
                        val = dp[k, j - 1] + penalty(i - k, alpha)
                        num = i - k
                candidates.append((val, ("PS", num)))
            else:
                val = dp[i - 1, j - 1]
                if ref[i - 1] != hyp[j - 1]:  # normal subst
                    val += 1
                    candidates.append((val, "S"))
                else:  # match
                    candidates.append((val, "C"))

            # deletion
            candidates.append((dp[i - 1, j] + 1, "D"))

            # insertion
            if hyp[j - 1] == placeholder:
                candidates.append((dp[i, j - 1] + alpha, "I"))
            else:
                candidates.append((dp[i, j - 1] + 1, "I"))

            best_cost = min(c[0] for c in candidates)
            best_candidates = [c for c in candidates if c[0] == best_cost]
            dp[i, j] = best_cost
            path[i][j] = best_candidates[0][1]

    ops = []
    i, j = n, m
    S, D, I = 0, 0, 0
    while i > 0 or j > 0:
        op = path[i][j]
        ops.append(op)
        if isinstance(op, str):
            if op in ("C", "S"):
                i -= 1
                j -= 1
            elif op == "D":
                i -= 1
            elif op == "I":
                j -= 1
        else:
            num = op[1]
            j -= 1
            i -= num
    ops.reverse()

    ref_aligned, hyp_aligned = [], []
    i, j = 0, 0

    for op in ops:
        if isinstance(op, str):
            if op == "C":
                ref_aligned.append(ref[i])
                hyp_aligned.append(hyp[j])
                i += 1
                j += 1
            elif op == "S":
                ref_aligned.append(ref[i])
                hyp_aligned.append(hyp[j])
                i += 1
                j += 1
                S += 1
            elif op == "D":
                ref_aligned.append(ref[i])
                hyp_aligned.append(None)
                i += 1
                D += 1
            elif op == "I":
                ref_aligned.append(None)
                hyp_aligned.append(hyp[j])
                j += 1
                I += 1
        else:
            num = op[1]
            ref_aligned.extend(ref[i : i + num])
            hyp_aligned.extend([placeholder] * num)
            i += num
            j += 1
            S += num

    return_dict = {
        "N": 0,
        "C": 0,
        "S": 0,
        "D": 0,
        "I": 0,
        "S_ph": 0,
        "I_ph": 0,
        "ph_errors": 0,
        "non_ph_errors": 0,
        "RAS": 0,
    }

    for r, h in zip(ref_aligned, hyp_aligned):
        if r == h and r is not None and h is not None and h != placeholder:
            return_dict['C'] += 1
        elif r != h and r is not None and h is not None and h != placeholder:
            return_dict['S'] += 1
        elif r != h and r is not None and h is None:
            return_dict['D'] += 1
        elif r != h and r is None and h is not None and h != placeholder:
            return_dict['I'] += 1
        elif r != h and r is not None and h is not None and h == placeholder:
            return_dict['S_ph'] += 1
        elif r != h and r is None and h is not None and h == placeholder:
            return_dict['I_ph'] += 1

    N = len(ref)
    return_dict['N'] = N
    return_dict['ph_errors'] = return_dict['S_ph'] + return_dict['I_ph']
    return_dict['non_ph_errors'] = return_dict['S'] + return_dict['I'] + return_dict['D']
    return_dict['M'] = return_dict['C'] + return_dict['S'] + return_dict['I'] + return_dict['S_ph'] + return_dict['I_ph']
    assert N == return_dict['C'] + return_dict['S'] + return_dict['D'] + return_dict['S_ph']
    return_dict['RAS'] = (return_dict['C'] - (return_dict['non_ph_errors'] + alpha * return_dict['ph_errors'])) / return_dict['N']

    return return_dict