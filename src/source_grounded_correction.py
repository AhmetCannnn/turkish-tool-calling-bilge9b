import re
import copy

def extract_quoted_source(query):

    patterns = [
        r'"([^"\n]+)"',
        r"(?<!\w)'([^'\n]+)'(?!\w)",
        r"“([^”\n]+)”",
        r"‘([^’\n]+)’"
    ]

    matches = []

    for pattern in patterns:
        matches.extend(re.findall(pattern, query))

    # Belirsiz durumlarda müdahale etme
    if len(matches) != 1:
        return None

    return matches[0]


def source_grounded_correction(query, parsed_call):

    corrected_call = copy.deepcopy(parsed_call)

    if not isinstance(corrected_call, dict):
        return corrected_call, False

    if corrected_call.get("tool") != "extract_information":
        return corrected_call, False

    arguments = corrected_call.get("arguments", {})
    generated_text = arguments.get("text")

    if not isinstance(generated_text, str):
        return corrected_call, False

    source_text = extract_quoted_source(query)

    if source_text is None:
        return corrected_call, False

    # Zaten doğru sınırlandırılmış metni değiştirme
    if generated_text == source_text:
        return corrected_call, False

    # Yalnızca model kaynak yerine kullanıcı isteğini
    # kopyalamışsa düzeltme uygula
    if (
        source_text in generated_text
        and generated_text.strip() == query.strip()
    ):

        arguments["text"] = source_text

        return corrected_call, True

    return corrected_call, False


def normalize_quote_style(text):

    return text.translate(str.maketrans({
        '"': "'",
        "“": "'",
        "”": "'",
        "‘": "'",
        "’": "'"
    })).strip()


def source_grounded_correction_v2(query, parsed_call):

    corrected_call = copy.deepcopy(parsed_call)

    if not isinstance(corrected_call, dict):
        return corrected_call, False

    if corrected_call.get("tool") != "extract_information":
        return corrected_call, False

    arguments = corrected_call.get("arguments", {})
    generated_text = arguments.get("text")

    if not isinstance(generated_text, str):
        return corrected_call, False

    source_text = extract_quoted_source(query)

    if source_text is None:
        return corrected_call, False

    if generated_text == source_text:
        return corrected_call, False

    if (
        normalize_quote_style(source_text)
        in normalize_quote_style(generated_text)
        and normalize_quote_style(generated_text)
        == normalize_quote_style(query)
    ):

        arguments["text"] = source_text

        return corrected_call, True

    return corrected_call, False
