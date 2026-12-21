"""BILGE-9B Hybrid Tool Calling Architecture v1.0."""

import ast
import copy
import json
import random
import re
import time
import torch

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from jsonschema import Draft202012Validator
from transformers import StoppingCriteria, StoppingCriteriaList

import transformers.tokenization_utils as tokenization_utils
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

tokenization_utils.PreTrainedTokenizerBase = PreTrainedTokenizerBase

from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import (
    build_transformers_prefix_allowed_tokens_fn,
    build_token_enforcer_tokenizer_data
)

CALL_SEED = 42

FEW_SHOT_K = 3

HYBRID_ALPHA = 0.75

LABELS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K']

PARAMETER_CONVENTIONS = {'date': {'format': 'ISO 8601 or relative keyword', 'relative_values': ['today', 'tomorrow', 'yesterday']}, 'currency': {'format': 'ISO 4217', 'examples': ['TRY', 'USD', 'EUR', 'GBP', 'JPY']}, 'language': {'format': 'ISO 639-1', 'examples': ['tr', 'en', 'de', 'fr', 'es']}, 'unit': {'format': 'canonical unit symbol', 'examples': ['km', 'm', 'cm', 'mm', 'kg', 'g', 'mg', 'L', 'mL', 'h', 'min', 's', '°C', '°F']}, 'number': {'format': 'JSON number'}, 'location': {'format': 'location name from user request'}, 'text': {'format': 'preserve source content'}, 'expression': {'format': 'arithmetic expression', 'operators': ['+', '-', '*', '/', '**']}, 'fields': {'format': 'array of requested field names'}, 'email': {'format': 'explicit recipient, subject and body'}, 'no_tool': {'arguments': {}}}

SEED = 42

TOOLS = {'get_weather': 'Belirli bir konumun hava durumunu veya hava tahminini getirir.', 'calculate': 'Matematiksel işlemleri ve sayısal hesaplamaları gerçekleştirir.', 'search_web': 'İnternette bilgi ve güncel kaynak araştırması yapar.', 'translate': 'Bir metni başka bir dile çevirir.', 'summarize': 'Verilen metni özetler.', 'get_current_time': 'Belirli bir konumun güncel saat ve tarih bilgisini getirir.', 'convert_currency': 'Para birimleri arasında dönüşüm yapar.', 'convert_unit': 'Ölçü birimleri arasında dönüşüm yapar.', 'extract_information': 'Verilen metinden istenen bilgileri çıkarır.', 'send_email': 'Belirtilen alıcıya e-posta gönderir.', 'no_tool': 'İstek herhangi bir araç kullanılmadan yanıtlanabilir.'}

TOOL_SCHEMAS = {'get_weather': {'type': 'object', 'properties': {'tool': {'type': 'string', 'enum': ['get_weather']}, 'arguments': {'type': 'object', 'properties': {'city': {'type': 'string'}, 'date': {'type': 'string'}}, 'required': ['city', 'date'], 'additionalProperties': False}}, 'required': ['tool', 'arguments'], 'additionalProperties': False}, 'calculate': {'type': 'object', 'properties': {'tool': {'type': 'string', 'enum': ['calculate']}, 'arguments': {'type': 'object', 'properties': {'expression': {'type': 'string'}}, 'required': ['expression'], 'additionalProperties': False}}, 'required': ['tool', 'arguments'], 'additionalProperties': False}, 'search_web': {'type': 'object', 'properties': {'tool': {'type': 'string', 'enum': ['search_web']}, 'arguments': {'type': 'object', 'properties': {'query': {'type': 'string'}}, 'required': ['query'], 'additionalProperties': False}}, 'required': ['tool', 'arguments'], 'additionalProperties': False}, 'translate': {'type': 'object', 'properties': {'tool': {'type': 'string', 'enum': ['translate']}, 'arguments': {'type': 'object', 'properties': {'text': {'type': 'string'}, 'target_language': {'type': 'string'}}, 'required': ['text', 'target_language'], 'additionalProperties': False}}, 'required': ['tool', 'arguments'], 'additionalProperties': False}, 'summarize': {'type': 'object', 'properties': {'tool': {'type': 'string', 'enum': ['summarize']}, 'arguments': {'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text'], 'additionalProperties': False}}, 'required': ['tool', 'arguments'], 'additionalProperties': False}, 'get_current_time': {'type': 'object', 'properties': {'tool': {'type': 'string', 'enum': ['get_current_time']}, 'arguments': {'type': 'object', 'properties': {'location': {'type': 'string'}}, 'required': ['location'], 'additionalProperties': False}}, 'required': ['tool', 'arguments'], 'additionalProperties': False}, 'convert_currency': {'type': 'object', 'properties': {'tool': {'type': 'string', 'enum': ['convert_currency']}, 'arguments': {'type': 'object', 'properties': {'amount': {'type': 'number'}, 'from_currency': {'type': 'string'}, 'to_currency': {'type': 'string'}}, 'required': ['amount', 'from_currency', 'to_currency'], 'additionalProperties': False}}, 'required': ['tool', 'arguments'], 'additionalProperties': False}, 'convert_unit': {'type': 'object', 'properties': {'tool': {'type': 'string', 'enum': ['convert_unit']}, 'arguments': {'type': 'object', 'properties': {'value': {'type': 'number'}, 'from_unit': {'type': 'string'}, 'to_unit': {'type': 'string'}}, 'required': ['value', 'from_unit', 'to_unit'], 'additionalProperties': False}}, 'required': ['tool', 'arguments'], 'additionalProperties': False}, 'extract_information': {'type': 'object', 'properties': {'tool': {'type': 'string', 'enum': ['extract_information']}, 'arguments': {'type': 'object', 'properties': {'text': {'type': 'string'}, 'fields': {'type': 'array', 'items': {'type': 'string'}}}, 'required': ['text', 'fields'], 'additionalProperties': False}}, 'required': ['tool', 'arguments'], 'additionalProperties': False}, 'send_email': {'type': 'object', 'properties': {'tool': {'type': 'string', 'enum': ['send_email']}, 'arguments': {'type': 'object', 'properties': {'recipient': {'type': 'string'}, 'subject': {'type': 'string'}, 'body': {'type': 'string'}}, 'required': ['recipient', 'subject', 'body'], 'additionalProperties': False}}, 'required': ['tool', 'arguments'], 'additionalProperties': False}, 'no_tool': {'type': 'object', 'properties': {'tool': {'type': 'string', 'enum': ['no_tool']}, 'arguments': {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False}}, 'required': ['tool', 'arguments'], 'additionalProperties': False}}

def hybrid_agent(query, request_id):

    torch.cuda.synchronize()
    start = time.perf_counter()

    # 1. Hibrit araç seçimi
    selection = hybrid_tool_select(
        query,
        request_id
    )

    selected_tool = selection["selected_tool"]

    # 2. Adaptif parametre üretimi
    arguments = generate_tool_arguments(
        query,
        selected_tool,
        request_id
    )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    return {
        "id": request_id,
        "query": query,
        "selected_tool": selected_tool,
        "final_call": arguments["final_call"],
        "json_valid": arguments["json_valid"],
        "schema_valid": arguments["schema_valid"],
        "fallback_used": arguments["fallback_used"],
        "correction_applied": arguments["correction_applied"],
        "selection_latency_seconds": selection["elapsed_seconds"],
        "argument_latency_seconds": arguments["elapsed_seconds"],
        "total_latency_seconds": elapsed,
        "total_generated_tokens": arguments["total_generated_tokens"],
        "peak_vram_gib": max(
            selection["peak_vram_gib"],
            arguments["peak_vram_gib"]
        ),
        "selection_details": selection,
        "argument_details": arguments
    }


def hybrid_tool_select(query, request_id):

    start = time.perf_counter()

    # Araç seçimine beklenen doğru araç verilmez
    item = {
        "id": request_id,
        "query": query,
        "expected_tool": None
    }

    # Mevcut V3 araç seçimi
    selection = retrieval_logit_predict_v3(item)

    # TF-IDF araç skorları
    query_vector = retrieval_vectorizer.transform([query])

    similarities = cosine_similarity(
        query_vector,
        pool_matrix
    )[0]

    retrieval_scores = {
        tool: 0.0 for tool in TOOLS
    }

    for example, score in zip(
        example_pool,
        similarities
    ):

        tool = example["expected_tool"]

        retrieval_scores[tool] = max(
            retrieval_scores[tool],
            float(score)
        )

    option_map = selection["option_map"]

    candidate_scores = {
        label: retrieval_scores[tool]
        for label, tool in option_map.items()
    }

    score_sum = sum(candidate_scores.values())

    if score_sum > 0:

        normalized_scores = {
            label: score / score_sum
            for label, score in candidate_scores.items()
        }

    else:

        normalized_scores = {
            label: 1 / len(candidate_scores)
            for label in candidate_scores
        }

    hybrid_scores = {
        label: (
            HYBRID_ALPHA
            * selection["candidate_probabilities"][label]
            + (1 - HYBRID_ALPHA)
            * normalized_scores[label]
        )
        for label in option_map
    }

    selected_label = max(
        hybrid_scores,
        key=hybrid_scores.get
    )

    selected_tool = option_map[selected_label]

    elapsed = time.perf_counter() - start

    return {
        "request_id": request_id,
        "query": query,
        "selected_tool": selected_tool,
        "selected_label": selected_label,
        "candidate_tools": list(option_map.values()),
        "hybrid_scores": hybrid_scores,
        "model_probabilities": selection[
            "candidate_probabilities"
        ],
        "normalized_retrieval_scores": normalized_scores,
        "hybrid_alpha": HYBRID_ALPHA,
        "elapsed_seconds": elapsed,
        "peak_vram_gib": selection["peak_vram_gib"]
    }


def retrieval_logit_predict_v3(item, k=3):

    prompt, option_map, expected_label = build_retrieval_prompt_v3(
        item, k=k
    )

    labels = list(option_map.keys())

    candidate_ids = torch.tensor(
        [
            tokenizer.encode(
                " " + label,
                add_special_tokens=False
            )[0]
            for label in labels
        ],
        device=model.device
    )

    inputs = tokenizer(
        prompt, return_tensors="pt"
    ).to(model.device)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    with torch.inference_mode():

        outputs = model(**inputs, use_cache=False)

        next_logits = outputs.logits[0, -1, :].float()

        candidate_logits = next_logits[candidate_ids]

        probabilities = torch.softmax(
            candidate_logits, dim=0
        )

        best_index = candidate_logits.argmax().item()

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    predicted_label = labels[best_index]
    predicted_tool = option_map[predicted_label]

    return {
        "id": item["id"],
        "query": item["query"],
        "expected_tool": item["expected_tool"],
        "expected_label": expected_label,
        "predicted_label": predicted_label,
        "predicted_tool": predicted_tool,
        "correct": predicted_tool == item["expected_tool"],
        "candidate_hit": item["expected_tool"] in option_map.values(),
        "valid_selection": True,
        "candidate_probability": probabilities[best_index].item(),
        "candidate_logits": dict(
            zip(labels, candidate_logits.cpu().tolist())
        ),
        "candidate_probabilities": dict(
            zip(labels, probabilities.cpu().tolist())
        ),
        "option_map": option_map,
        "elapsed_seconds": elapsed,
        "generated_tokens": 0,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3
    }


def build_retrieval_prompt_v3(item, k=3):

    ranked_tools = retrieve_tools_v3(item["query"], k=k)

    candidate_tools = [
        tool for tool, score in ranked_tools
    ]

    # Benzerlik sırasının model kararını yönlendirmemesi
    # için adayları deterministik olarak karıştırıyoruz.
    rng = random.Random(f"{SEED}:{item['id']}")
    rng.shuffle(candidate_tools)

    option_map = dict(zip(LABELS[:len(candidate_tools)], candidate_tools))

    options = "\n".join(
        f"{label}) {tool}: {TOOLS[tool]}"
        for label, tool in option_map.items()
    )

    prompt = (
        "Kullanıcının isteğine en uygun aracı seç.\n"
        "Sadece doğru seçeneğin harfini yaz.\n\n"
        f"Kullanıcı isteği: {item['query']}\n\n"
        f"{options}\n\n"
        "Doğru cevap:"
    )

    expected_label = next(
        (
            label for label, tool in option_map.items()
            if tool == item["expected_tool"]
        ),
        None
    )

    return prompt, option_map, expected_label


def retrieve_tools_v3(query, k=3):

    ranked = original_retrieve_tools(
        query, k=len(TOOLS)
    )

    selected = ranked[:k]

    if "no_tool" not in dict(selected):
        selected.append(
            ("no_tool", dict(ranked)["no_tool"])
        )

    return selected


def retrieve_tools(query, k=3):

    query_vector = retrieval_vectorizer.transform([query])

    similarities = cosine_similarity(
        query_vector,
        pool_matrix
    )[0]

    tool_scores = {tool: 0.0 for tool in TOOLS}

    for example, similarity in zip(example_pool, similarities):

        tool = example["expected_tool"]

        tool_scores[tool] = max(
            tool_scores[tool],
            float(similarity)
        )

    ranked_tools = sorted(
        tool_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked_tools[:k]


def generate_tool_arguments(query, selected_tool, request_id):

    start = time.perf_counter()

    # Buradaki expected_tool, veri setinin doğru cevabı değil,
    # araç seçim mekanizmasının seçtiği araçtır.
    item = {
        "id": request_id,
        "query": query,
        "expected_tool": selected_tool
    }

    prompt = build_few_shot_call_prompt(item)

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    prompt_length = inputs["input_ids"].shape[1]

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    attempts = []

    for constrained in [False, True]:

        generation_kwargs = {
            "max_new_tokens": 256,
            "do_sample": False,
            "repetition_penalty": 1.0,
            "pad_token_id": tokenizer.pad_token_id,
            "stopping_criteria": StoppingCriteriaList([
                JSONStoppingCriteria(
                    tokenizer,
                    prompt_length
                )
            ])
        }

        if constrained:

            parser = JsonSchemaParser(
                TOOL_SCHEMAS[selected_tool]
            )

            generation_kwargs["prefix_allowed_tokens_fn"] = (
                build_transformers_prefix_allowed_tokens_fn(
                    enforcer_tokenizer_data,
                    parser
                )
            )

        with torch.inference_mode():

            outputs = model.generate(
                **inputs,
                **generation_kwargs
            )

        torch.cuda.synchronize()

        new_tokens = outputs[0][prompt_length:]

        response = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True
        )

        try:

            parsed_call = json.loads(
                response.strip(),
                object_pairs_hook=reject_duplicate_keys,
                parse_constant=reject_constant
            )

            json_valid = True

        except (ValueError, TypeError):

            parsed_call = None
            json_valid = False

        schema_valid = (
            json_valid
            and Draft202012Validator(
                TOOL_SCHEMAS[selected_tool]
            ).is_valid(parsed_call)
        )

        attempts.append({
            "constrained": constrained,
            "response": response,
            "json_valid": json_valid,
            "schema_valid": schema_valid,
            "generated_tokens": len(new_tokens)
        })

        # Geçerli çıktı varsa yeniden üretim yapma
        if schema_valid:
            break

    correction_applied = False

    if schema_valid:

        parsed_call, correction_applied = (
            source_grounded_correction_v2(
                query,
                parsed_call
            )
        )

        schema_valid = Draft202012Validator(
            TOOL_SCHEMAS[selected_tool]
        ).is_valid(parsed_call)

    elapsed = time.perf_counter() - start

    return {
        "request_id": request_id,
        "selected_tool": selected_tool,
        "final_call": parsed_call if schema_valid else None,
        "json_valid": json_valid,
        "schema_valid": schema_valid,
        "fallback_used": len(attempts) > 1,
        "correction_applied": correction_applied,
        "total_generated_tokens": sum(
            r["generated_tokens"] for r in attempts
        ),
        "elapsed_seconds": elapsed,
        "peak_vram_gib": (
            torch.cuda.max_memory_allocated()
            / 1024**3
        ),
        "attempts": attempts
    }


def build_few_shot_call_prompt(item):

    tool = item["expected_tool"]

    candidates = [
        r for r in call_example_pool
        if r["expected_tool"] == tool
    ]

    rng = random.Random(f"{CALL_SEED}:{item['id']}")

    examples = rng.sample(
        candidates,
        FEW_SHOT_K
    )

    example_text = "\n\n".join(
        f"Kullanıcı isteği: {r['query']}\n"
        f"JSON: {json.dumps(r['expected_call'], ensure_ascii=False)}"
        for r in examples
    )

    original_prompt = build_call_prompt(item)

    prefix, separator, suffix = original_prompt.rpartition(
        "\n\nKullanıcı isteği:"
    )

    assert separator

    return (
        prefix
        + "\n\nÖrnekler:\n\n"
        + example_text
        + separator
        + suffix
    )


def build_call_prompt(item):

    tool = item["expected_tool"]

    schema_text = json.dumps(
        TOOL_SCHEMAS[tool],
        ensure_ascii=False
    )

    conventions_text = json.dumps(
        PARAMETER_CONVENTIONS,
        ensure_ascii=False
    )

    return (
        "Kullanıcı isteğine göre belirtilen aracın "
        "parametrelerini oluştur.\n"
        "Yalnızca geçerli bir JSON nesnesi üret.\n"
        "Açıklama veya Markdown kullanma.\n"
        "Kaynak metinleri değiştirme.\n\n"
        f"Araç: {tool}\n"
        f"Araç açıklaması: {TOOLS[tool]}\n\n"
        f"JSON şeması: {schema_text}\n\n"
        f"Parametre kuralları: {conventions_text}\n\n"
        f"Kullanıcı isteği: {item['query']}\n\n"
        "JSON:"
    )


def reject_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        if key in result:
            raise ValueError(f"Duplicate key: {key}")

        result[key] = value

    return result


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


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


def normalize_quote_style(text):

    return text.translate(str.maketrans({
        '"': "'",
        "“": "'",
        "”": "'",
        "‘": "'",
        "’": "'"
    })).strip()


def evaluate_agent(result, item):

    final_call = result["final_call"]

    tool_correct = (
        result["selected_tool"] == item["expected_tool"]
    )

    strict_correct = (
        tool_correct
        and result["schema_valid"]
        and final_call == item["expected_call"]
    )

    semantic_correct = strict_correct

    if (
        not strict_correct
        and tool_correct
        and result["schema_valid"]
        and item["expected_tool"] == "calculate"
        and isinstance(final_call, dict)
    ):

        semantic_correct = expressions_equivalent(
            final_call["arguments"]["expression"],
            item["expected_arguments"]["expression"]
        )

    return {
        **result,
        "expected_tool": item["expected_tool"],
        "expected_call": item["expected_call"],
        "tool_correct": tool_correct,
        "strict_call_correct": strict_correct,
        "semantic_call_correct": semantic_correct
    }


def expressions_equivalent(first, second):

    try:
        return (
            normalize_expression(first)
            == normalize_expression(second)
        )

    except (SyntaxError, ValueError, TypeError, RecursionError):
        return False


def normalize_expression(expression):

    tree = ast.parse(expression.strip(), mode="eval")

    def normalize(node):

        if isinstance(node, ast.Expression):
            return normalize(node.body)

        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                raise ValueError("Unsupported constant")

            return ("number", node.value)

        if isinstance(node, ast.UnaryOp):

            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                raise ValueError("Unsupported unary operator")

            return (
                type(node.op).__name__,
                normalize(node.operand)
            )

        if isinstance(node, ast.BinOp):

            if not isinstance(
                node.op,
                (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
            ):
                raise ValueError("Unsupported operator")

            left = normalize(node.left)
            right = normalize(node.right)

            operator = type(node.op).__name__

            # Toplama ve çarpmanın değişme özelliği
            if isinstance(node.op, (ast.Add, ast.Mult)):
                left, right = sorted(
                    [left, right],
                    key=repr
                )

            return (operator, left, right)

        raise ValueError("Unsupported expression")

    return normalize(tree)



decoder = json.JSONDecoder(
    object_pairs_hook=reject_duplicate_keys,
    parse_constant=reject_constant
)


class JSONStoppingCriteria(StoppingCriteria):

    def __init__(self, tokenizer, prompt_length):

        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores, **kwargs):

        generated_ids = input_ids[0][self.prompt_length:]

        text = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True
        ).lstrip()

        try:

            obj, end = decoder.raw_decode(text)

            completed = isinstance(obj, dict)

        except (ValueError, TypeError):

            completed = False

        return torch.tensor(
            [completed],
            dtype=torch.bool,
            device=input_ids.device
        )

def original_retrieve_tools(query, k=3):

    query_vector = retrieval_vectorizer.transform([query])

    similarities = cosine_similarity(
        query_vector,
        pool_matrix
    )[0]

    tool_scores = {tool: 0.0 for tool in TOOLS}

    for example, similarity in zip(example_pool, similarities):

        tool = example["expected_tool"]

        tool_scores[tool] = max(
            tool_scores[tool],
            float(similarity)
        )

    ranked_tools = sorted(
        tool_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked_tools[:k]



def initialize(loaded_model, loaded_tokenizer,
               selection_pool, calling_pool):
    global model, tokenizer
    global example_pool, call_example_pool
    global retrieval_vectorizer, pool_matrix
    global enforcer_tokenizer_data

    model = loaded_model
    tokenizer = loaded_tokenizer

    example_pool = selection_pool
    call_example_pool = calling_pool

    retrieval_vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        sublinear_tf=True
    )

    pool_matrix = retrieval_vectorizer.fit_transform(
        [item["query"] for item in example_pool]
    )

    enforcer_tokenizer_data = (
        build_token_enforcer_tokenizer_data(tokenizer)
    )

