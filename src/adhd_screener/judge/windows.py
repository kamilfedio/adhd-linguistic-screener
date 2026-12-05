MIN_WINDOW_WORDS = 60  # the lower edge of the norm range: shorter text is not assessed


def turn_offsets(turns: tuple[str, ...]) -> list[int]:
    pos, offs = 0, []
    for i, t in enumerate(turns):
        offs.append(pos)
        pos += len(t) + (2 if i + 1 < len(turns) else 0)
    return offs


def pack_windows(turns: tuple[str, ...], max_words: int = 300) -> list[tuple[str, int]]:
    if not turns:
        return []
    offs = turn_offsets(turns)
    out: list[tuple[str, int]] = []
    i, n = 0, len(turns)
    while i < n:
        if len(turns[i].split()) > max_words:
            out.append((turns[i], offs[i]))
            i += 1
            continue
        j = i + 1
        words = len(turns[i].split())
        while j < n and len(turns[j].split()) <= max_words:
            extra = len(turns[j].split())
            if words + extra > max_words:
                break
            words += extra
            j += 1
        out.append(("\n\n".join(turns[i:j]), offs[i]))
        i = j
    return out
