import json
import re

TOOL_CALLS_SPAN = re.compile(r'\{\s*"type":\s*"tool_calls",\s*"content":\s*\[.*?\]\s*\}', re.DOTALL)
TOOL_CALLS_START = re.compile(r'\{\s*"type":\s*"tool_calls",\s*"content":\s*\[')
TEXT_MESSAGE_SPAN = re.compile(r'\{\s*"type":\s*"text_message",\s*"content":\s*".*?"\s*\}')
KEPT_ESCAPES = '"/\\'
CONTROL_ESCAPES = "bfnrt"
HEX = "0123456789abcdefABCDEF"
LETTERS = re.compile(r"[A-Za-z]+")
TRAILING_COMMA = re.compile(r",\s*(\}|\])")
OPENERS = {"{": "}", "[": "]"}
LATEX_COMMANDS = frozenset(
    """
    backepsilon backprime backsim backslash bar barwedge because begin beta beth between bf bfseries bibitem big bigcap
    bigcirc bigcup bigg biggl biggr bigl bigodot bigoplus bigotimes bigr bigskip bigsqcup bigstar bigtriangledown
    bigtriangleup biguplus bigvee bigwedge binom blacksquare blacktriangle blacktriangleleft blacktriangleright
    bm bmatrix bmod boldsymbol bot bowtie boxdot boxed boxminus boxplus boxtimes brace bracevert brack breve bullet
    bumpeq
    fallingdotseq fbox fboxsep fcolorbox fill flat flushleft flushright fontsize footnote footnotesize forall frac frak
    frenchspacing frown
    nabla napprox natural ncong ne nearrow neg neq newcommand newenvironment newline newpage newtheorem nexists ngeq
    ngeqslant ngtr ni nleftarrow nleftrightarrow nleq nleqslant nless nmid nobreak nocite nolimits nolinebreak nonumber
    nopagebreak normalsize not notag notin nparallel nprec nrightarrow nshortmid nshortparallel nsim nsubset noindent
    nsubseteq nsucc nsupset nsupseteq nu nvdash nwarrow
    raggedleft raggedright raisebox rangle rbrace rbrack rceil ref renewcommand rfloor rho rhd right rightarrow
    rightarrowtail rightharpoondown rightharpoonup rightleftarrows rightleftharpoons rightrightarrows rightsquigarrow
    rightthreetimes risingdotseq rlap rm rmfamily rmoustache rotatebox rrbracket rtimes rule rvert rVert
    tag tan tanh tau tbinom text textasciitilde textbackslash textbar textbf textbullet textcolor textdegree
    textgreater textheight textit textless textmd textnormal textrm textsc textsf textsl textstyle textsubscript
    textsuperscript texttt textup textwidth tfrac therefore theta thinspace tilde times tiny to top triangle
    """.split()
)


def _is_latex_command(text, index):
    match = LETTERS.match(text, index)
    return match is not None and match.group(0) in LATEX_COMMANDS


def _parses(text):
    try:
        json.loads(TRAILING_COMMA.sub(r"\1", text))
    except ValueError:
        return False
    return True


def repair_json_escapes(text):
    out = []
    i = 0
    size = len(text)
    while i < size:
        char = text[i]
        if char != "\\":
            out.append(char)
            i += 1
            continue
        following = text[i + 1] if i + 1 < size else ""
        if following and following in KEPT_ESCAPES:
            out.append(text[i : i + 2])
            i += 2
        elif following == "u" and len(text) >= i + 6 and all(c in HEX for c in text[i + 2 : i + 6]):
            out.append(text[i : i + 6])
            i += 6
        elif following and following in CONTROL_ESCAPES and not _is_latex_command(text, i + 1):
            out.append(text[i : i + 2])
            i += 2
        else:
            out.append("\\\\")
            i += 1
    return "".join(out)


def _outside_strings(text):
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        else:
            yield index, char
    if in_string:
        raise ValueError("unterminated string")


def _with_closers(text):
    expected = []
    pieces = []
    last = 0
    try:
        for index, char in _outside_strings(text):
            if char in OPENERS:
                expected.append(OPENERS[char])
            elif char in OPENERS.values():
                if char not in expected:
                    return None
                missing = []
                while expected[-1] != char:
                    missing.append(expected.pop())
                expected.pop()
                if missing:
                    pieces += [text[last:index], "".join(missing)]
                    last = index
                if not expected:
                    return "".join(pieces) + text[last : index + 1], text[index + 1 :]
    except ValueError:
        return None
    return "".join(pieces) + text[last:] + "".join(reversed(expected)), ""


def _close(text):
    balanced = _with_closers(text)
    if balanced is None:
        return None
    document, rest = balanced
    repaired = repair_json_escapes(document)
    return repaired + rest if _parses(repaired) else None


def _repair_json(text):
    repaired = repair_json_escapes(text)
    if _parses(repaired):
        return repaired
    return _close(text) or repaired


def _repair_span(content, pattern, start_pattern):
    match = pattern.search(content)
    if match is not None:
        span = match.group(0)
        if _parses(span):
            return content
        repaired = _repair_json(span)
        if _parses(repaired):
            return content[: match.start()] + repaired + content[match.end() :]
    if start_pattern is not None:
        start = start_pattern.search(content)
        if start is not None:
            closed = _close(content[start.start() :])
            if closed is not None:
                return content[: start.start()] + closed
    if match is None:
        return None
    return content[: match.start()] + repaired + content[match.end() :]


def repair_content(content):
    for pattern, start_pattern in ((TOOL_CALLS_SPAN, TOOL_CALLS_START), (TEXT_MESSAGE_SPAN, None)):
        repaired = _repair_span(content, pattern, start_pattern)
        if repaired is not None:
            return repaired
    return content


def repair_chat_body(body):
    try:
        data = json.loads(body)
        choices = data.get("choices") if isinstance(data, dict) else None
    except (TypeError, ValueError):
        return body
    if not isinstance(choices, list):
        return body
    changed = False
    for choice in choices:
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            repaired = repair_content(content)
            if repaired != content:
                message["content"] = repaired
                changed = True
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            arguments = function.get("arguments") if isinstance(function, dict) else None
            if isinstance(arguments, str) and not _parses(arguments):
                repaired = _repair_json(arguments)
                if repaired != arguments:
                    function["arguments"] = repaired
                    changed = True
    return json.dumps(data).encode() if changed else body
