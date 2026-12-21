"""
BILGE-9B Baseline Agent Architecture
Version: 1.0

Recovered from the original experiment notebook.
Original prediction functions are preserved.
"""

import json
import random
import string
import re
import time
import torch

from jsonschema import Draft202012Validator

SEED = 42

model = None
tokenizer = None
agent_module = None
TOOLS = None
LABELS = None


def initialize(loaded_model, loaded_tokenizer, hybrid_module):
    global model, tokenizer, agent_module, TOOLS, LABELS

    model = loaded_model
    tokenizer = loaded_tokenizer
    agent_module = hybrid_module

    TOOLS = dict(hybrid_module.TOOLS)
    LABELS = list(string.ascii_uppercase[:len(TOOLS)])


def baseline_tool_select(item):

    rng = random.Random(f"{SEED}:{item['id']}")

    tool_names = list(TOOLS.keys())
    rng.shuffle(tool_names)

    option_map = dict(zip(LABELS, tool_names))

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

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    inputs = tokenizer(
        prompt, return_tensors="pt"
    ).to(model.device)

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]

    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    ).strip()

    match = re.match(r"^([A-K])\b", response)

    predicted_label = match.group(1) if match else None
    predicted_tool = option_map.get(predicted_label)

    return {
        "id": item["id"],
        "query": item["query"],
        "expected_tool": item["expected_tool"],
        "predicted_tool": predicted_tool,
        "predicted_label": predicted_label,
        "response": response,
        "option_map": option_map,
        "correct": predicted_tool == item["expected_tool"],
        "valid_selection": predicted_tool is not None,
        "exact_match": response in LABELS,
        "difficulty": item["difficulty"],
        "elapsed_seconds": elapsed,
        "generated_tokens": len(generated_ids),
        "peak_vram_gib":
            torch.cuda.max_memory_allocated() / 1024**3
    }

def baseline_agent(query, request_id):

    torch.cuda.synchronize()
    start = time.perf_counter()

    # 1. Baseline araç seçimi
    selection = baseline_tool_select({
        "id": request_id,
        "query": query,
        "expected_tool": None,
        "difficulty": None
    })

    selected_tool = selection["predicted_tool"]

    final_call = None
    json_valid = False
    schema_valid = False
    response = ""
    generated_tokens = 0
    argument_latency = 0.0
    peak_vram = selection["peak_vram_gib"]

    # 2. Zero-shot parametre üretimi
    if selected_tool is not None:

        prompt = agent_module.build_call_prompt({
            "id": request_id,
            "query": query,
            "expected_tool": selected_tool
        })

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        arg_start = time.perf_counter()

        inputs = tokenizer(
            prompt,
            return_tensors="pt"
        ).to(model.device)

        with torch.inference_mode():

            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.pad_token_id
            )

        torch.cuda.synchronize()

        new_ids = outputs[0][inputs["input_ids"].shape[1]:]

        generated_tokens = len(new_ids)

        response = tokenizer.decode(
            new_ids,
            skip_special_tokens=True
        ).strip()

        # 3. Katı JSON doğrulaması
        try:

            parsed = json.loads(
                response,
                object_pairs_hook=agent_module.reject_duplicate_keys,
                parse_constant=agent_module.reject_constant
            )

            json_valid = True

            validator = Draft202012Validator(
                agent_module.TOOL_SCHEMAS[selected_tool]
            )

            schema_valid = validator.is_valid(parsed)

            if schema_valid:
                final_call = parsed

        except (ValueError, TypeError):
            pass

        torch.cuda.synchronize()

        argument_latency = time.perf_counter() - arg_start

        peak_vram = max(
            peak_vram,
            torch.cuda.max_memory_allocated() / 1024**3
        )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    return {
        "id": request_id,
        "query": query,
        "selected_tool": selected_tool,
        "final_call": final_call,
        "json_valid": json_valid,
        "schema_valid": schema_valid,
        "fallback_used": False,
        "correction_applied": False,
        "selection_latency_seconds":
            selection["elapsed_seconds"],
        "argument_latency_seconds": argument_latency,
        "total_latency_seconds": elapsed,
        "total_generated_tokens":
            selection["generated_tokens"] + generated_tokens,
        "peak_vram_gib": peak_vram,
        "selection_details": selection,
        "argument_response": response
    }
