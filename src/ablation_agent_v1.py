
"""Controlled NF4 ablation experiments."""

import types
import hashlib
import re
import time
import torch


GPU_VARIANTS = {
    "A0", "A1", "A2", "A4", "A5", "A6", "A10"
}


def replace_once(source, old, new):

    count = source.count(old)

    if count != 1:
        raise RuntimeError(
            f"Expected one source match, found {count}: {old}"
        )

    return source.replace(old, new, 1)


def generative_selection(module, item, k=3):

    prompt, option_map, expected_label = (
        module.build_retrieval_prompt_v3(item, k=k)
    )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    inputs = module.tokenizer(
        prompt,
        return_tensors="pt"
    ).to(module.model.device)

    with torch.inference_mode():

        outputs = module.model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            repetition_penalty=1.0,
            pad_token_id=module.tokenizer.pad_token_id
        )

    torch.cuda.synchronize()

    new_ids = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    response = module.tokenizer.decode(
        new_ids,
        skip_special_tokens=True
    ).strip()

    match = re.match(r"^([A-K])\b", response)

    label = match.group(1) if match else None

    if label not in option_map:
        label = None

    probabilities = {
        candidate: float(candidate == label)
        for candidate in option_map
    }

    return {
        "option_map": option_map,
        "candidate_probabilities": probabilities,
        "predicted_label": label,
        "predicted_tool": option_map.get(label),
        "valid_selection": label is not None,
        "response": response,
        "generated_tokens": len(new_ids),
        "elapsed_seconds": time.perf_counter() - start,
        "peak_vram_gib": (
            torch.cuda.max_memory_allocated() / 1024**3
        )
    }


def build_variant(
    variant_id,
    architecture_path,
    expected_sha256,
    model,
    tokenizer,
    selection_pool,
    calling_pool
):

    if variant_id not in GPU_VARIANTS:
        raise ValueError(variant_id)

    source_bytes = architecture_path.read_bytes()

    actual_hash = hashlib.sha256(
        source_bytes
    ).hexdigest()

    assert actual_hash == expected_sha256

    source = source_bytes.decode("utf-8")

    # A1: Evaluate all eleven tools.
    if variant_id == "A1":

        source = replace_once(
            source,
            "selection = retrieval_logit_predict_v3(item)",
            "selection = retrieval_logit_predict_v3(item, k=11)"
        )

    # A4: Remove mandatory no_tool inclusion.
    elif variant_id == "A4":

        source = replace_once(
            source,
            'if "no_tool" not in dict(selected):',
            'if False:'
        )

    # A5: Use the original zero-shot prompt.
    elif variant_id == "A5":

        source = replace_once(
            source,
            "prompt = build_few_shot_call_prompt(item)",
            "prompt = build_call_prompt(item)"
        )

    # A6: Remove custom JSON stopping.
    elif variant_id == "A6":

        source = replace_once(
            source,
            "        if constrained:",
            '        generation_kwargs.pop("stopping_criteria", None)\n'
            "        if constrained:"
        )

    # A10: Change repetition penalty only.
    elif variant_id == "A10":

        source = replace_once(
            source,
            '"repetition_penalty": 1.0,',
            '"repetition_penalty": 1.1,'
        )

    # Create an isolated architecture namespace.
    module = types.ModuleType(
        f"hybrid_ablation_{variant_id}"
    )

    module.__file__ = str(architecture_path)

    exec(
        compile(
            source,
            str(architecture_path),
            "exec"
        ),
        module.__dict__
    )

    module.initialize(
        model,
        tokenizer,
        selection_pool,
        calling_pool
    )

    # A2: Replace next-token logits with generated labels.
    if variant_id == "A2":

        original_hybrid_select = module.hybrid_tool_select

        selection_cache = {}

        def replacement_predict(item, k=3):

            result = generative_selection(
                module, item, k
            )

            selection_cache["result"] = result

            return result

        module.retrieval_logit_predict_v3 = (
            replacement_predict
        )

        def wrapped_hybrid_select(query, request_id):

            selection_cache.clear()

            result = original_hybrid_select(
                query,
                request_id
            )

            generated = selection_cache["result"]

            result["generated_response"] = (
                generated["response"]
            )

            result["generated_tokens"] = (
                generated["generated_tokens"]
            )

            result["valid_selection"] = (
                generated["valid_selection"]
            )

            # Frozen protocol: invalid labels count as errors.
            if not generated["valid_selection"]:

                result["selected_label"] = None
                result["selected_tool"] = None

            return result

        module.hybrid_tool_select = wrapped_hybrid_select

    return module


def predict_selection(module, item):

    result = module.hybrid_tool_select(
        item["query"],
        item["id"]
    )

    selected_tool = result["selected_tool"]

    return {
        **result,
        "id": item["id"],
        "query": item["query"],
        "expected_tool": item["expected_tool"],
        "difficulty": item["difficulty"],
        "predicted_tool": selected_tool,
        "candidate_hit": (
            item["expected_tool"]
            in result["candidate_tools"]
        ),
        "correct": (
            selected_tool == item["expected_tool"]
        )
    }


def predict_end_to_end(module, item):

    result = module.hybrid_agent(
        item["query"],
        item["id"]
    )

    result = module.evaluate_agent(
        result,
        item
    )

    result["difficulty"] = item["difficulty"]

    return result
