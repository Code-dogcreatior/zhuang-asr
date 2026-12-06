import re

_ALLOWED = set("abcdefghijklmnopqrstuvwxyz' -")

def norm_text(s: str) -> str:
    """Normalize Zhuang Latin for MMS-zyb vocab (letters + space + ' + -)."""
    s = s.lower().strip()
    s = (s.replace('：', ' ').replace('，', ' ').replace('。', ' ')
           .replace('；', ' ').replace('！', ' ').replace('？', ' ')
           .replace('、', ' ').replace('％', ' ').replace('＋', ' ')
           .replace('(', ' ').replace(')', ' ').replace('"', ' ')
           .replace(',', ' ').replace('.', ' ').replace(':', ' ')
           .replace(';', ' ').replace('!', ' ').replace('?', ' ')
           .replace('%', ' ').replace('+', ' '))
    # keep letters, space, apostrophe, hyphen; drop digits/others
    out = []
    for ch in s:
        if 'a' <= ch <= 'z' or ch in "'-":
            out.append(ch)
        elif ch.isspace():
            out.append(' ')
        # else drop
    s = re.sub(r'\s+', ' ', ''.join(out)).strip()
    return s
