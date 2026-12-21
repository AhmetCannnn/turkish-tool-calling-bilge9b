def offline_metrics(rows, task):

    n = len(rows)

    metrics = {
        "total_samples": n,
        "mean_latency_seconds": None,
        "median_latency_seconds": None,
        "p95_latency_seconds": None,
        "peak_vram_gib": None
    }

    if task == "selection":

        correct = sum(
            bool(r["correct"]) for r in rows
        )

        candidate_hits = sum(
            bool(r["candidate_hit"]) for r in rows
        )

        metrics.update({
            "correct_count": correct,
            "accuracy": correct / n,
            "candidate_recall": candidate_hits / n,
            "conditional_accuracy": (
                correct / candidate_hits
                if candidate_hits else None
            )
        })

    else:

        for key in [
            "tool_correct",
            "json_valid",
            "schema_valid",
            "strict_call_correct",
            "semantic_call_correct"
        ]:

            count = sum(
                bool(r[key]) for r in rows
            )

            metrics[f"{key}_count"] = count
            metrics[f"{key}_rate"] = count / n

        tool_correct = metrics["tool_correct_count"]

        metrics.update({
            "conditional_semantic_accuracy": (
                metrics["semantic_call_correct_count"]
                / tool_correct
                if tool_correct else None
            ),
            "fallback_count": sum(
                bool(r["fallback_used"])
                for r in rows
            ),
            "correction_count": sum(
                bool(r["correction_applied"])
                for r in rows
            ),
            "mean_generated_tokens": statistics.mean(
                r["total_generated_tokens"]
                for r in rows
            )
        })

    return metrics

def offline_comparison(rows, task):

    metric_key = (
        "correct"
        if task == "selection"
        else "semantic_call_correct"
    )

    both_correct = 0
    reference_only = 0
    ablation_only = 0
    both_wrong = 0

    for row in rows:

        a = bool(row["reference_correct"])
        b = bool(row[metric_key])

        if a and b:
            both_correct += 1

        elif a and not b:
            reference_only += 1

        elif not a and b:
            ablation_only += 1

        else:
            both_wrong += 1

    discordant = reference_only + ablation_only

    p_value = (
        float(
            binomtest(
                reference_only,
                discordant,
                p=0.5
            ).pvalue
        )
        if discordant else 1.0
    )

    n = len(rows)

    reference_accuracy = (
        both_correct + reference_only
    ) / n

    ablation_accuracy = (
        both_correct + ablation_only
    ) / n

    return {
        "both_correct": both_correct,
        "reference_only_correct": reference_only,
        "ablation_only_correct": ablation_only,
        "both_wrong": both_wrong,
        "reference_accuracy": reference_accuracy,
        "ablation_accuracy": ablation_accuracy,
        "ablation_minus_reference_pp": (
            ablation_accuracy - reference_accuracy
        ) * 100,
        "component_contribution_pp": (
            reference_accuracy - ablation_accuracy
        ) * 100,
        "mcnemar_exact_p_value": p_value,
        "holm_adjusted_p_value": None
    }

def create_ablation_variant(variant_id):

    return ablation_module.build_variant(
        variant_id,
        architecture_path,
        architecture_hash,
        model,
        tokenizer,
        example_pool,
        call_example_pool
    )

def gpu_metrics(rows, task):

    metrics = offline_metrics(rows, task)

    latency_key = (
        "elapsed_seconds"
        if task == "selection"
        else "total_latency_seconds"
    )

    latencies = [
        float(r[latency_key])
        for r in rows
    ]

    metrics.update({
        "mean_latency_seconds": statistics.mean(latencies),
        "median_latency_seconds": statistics.median(latencies),
        "p95_latency_seconds": float(
            np.percentile(latencies, 95)
        ),
        "peak_vram_gib": max(
            float(r["peak_vram_gib"])
            for r in rows
        )
    })

    if task == "selection":

        metrics["valid_selection_rate"] = (
            sum(
                r["selected_tool"] in TOOLS
                for r in rows
            ) / len(rows)
        )

        metrics["mean_generated_tokens"] = (
            statistics.mean(
                r.get("generated_tokens", 0)
                for r in rows
            )
        )

    return metrics

def attach_reference(row, item, task):

    reference = reference_maps[task][item["id"]]

    assert reference["query"] == item["query"]

    if task == "selection":

        row["reference_correct"] = bool(
            reference["correct"]
        )

        row["reference_selected_tool"] = (
            reference["selected_tool"]
        )

    else:

        row["reference_correct"] = bool(
            reference["semantic_call_correct"]
        )

        row["reference_final_call"] = (
            reference["final_call"]
        )

    return row

def verify_a0(rows, task):

    if task == "selection":

        keys = [
            "selected_tool",
            "selected_label",
            "candidate_tools",
            "correct"
        ]

    else:

        keys = [
            "selected_tool",
            "final_call",
            "json_valid",
            "schema_valid",
            "strict_call_correct",
            "semantic_call_correct",
            "fallback_used",
            "correction_applied"
        ]

    mismatches = []

    for row in rows:

        reference = reference_maps[task][row["id"]]

        differences = [
            key for key in keys
            if row[key] != reference[key]
        ]

        if differences:

            mismatches.append({
                "id": row["id"],
                "different_fields": differences
            })

    return {
        "total_samples": len(rows),
        "matching_samples": len(rows) - len(mismatches),
        "mismatching_samples": len(mismatches),
        "mismatches": mismatches,
        "fully_reproduced": len(mismatches) == 0
    }

def print_gpu_summary(report):

    metrics = report["metrics"]
    comparison = report["comparison"]

    print("\n--- DENEY SONUCU ---")

    print("Varyant:", report["variant_id"])
    print("Görev:", report["task"])
    print("Örnek:", metrics["total_samples"])

    print(
        "Referans başarı:",
        f"{comparison['reference_accuracy'] * 100:.2f}%"
    )

    print(
        "Deney başarısı:",
        f"{comparison['ablation_accuracy'] * 100:.2f}%"
    )

    print(
        "Bileşen katkısı:",
        f"{comparison['component_contribution_pp']:+.2f} pp"
    )

    print(
        "Ortalama latency:",
        f"{metrics['mean_latency_seconds']:.4f} s"
    )

    print(
        "P95 latency:",
        f"{metrics['p95_latency_seconds']:.4f} s"
    )

    print(
        "Peak VRAM:",
        f"{metrics['peak_vram_gib']:.4f} GiB"
    )

    print(
        "McNemar p:",
        f"{comparison['mcnemar_exact_p_value']:.6e}"
    )

    if report["task"] == "end_to_end":

        print(
            "JSON geçerliliği:",
            f"{metrics['json_valid_rate'] * 100:.2f}%"
        )

        print(
            "Schema uyumu:",
            f"{metrics['schema_valid_rate'] * 100:.2f}%"
        )

        print("Fallback:", metrics["fallback_count"])

    if report["variant_id"] == "A0":

        verification = report["reference_verification"]

        print(
            "Referans eşleşmesi:",
            f"{verification['matching_samples']}/"
            f"{verification['total_samples']}"
        )

    print(
        "Aktif deney süresi:",
        f"{report['active_wall_seconds']:.2f} s"
    )

def run_gpu_ablation(variant_id, task):

    assert variant_id in GPU_VARIANTS
    assert task in ["selection", "end_to_end"]

    assert (
        GPU_VARIANTS[variant_id]["task"]
        in [task, "both"]
    )

    assert torch.cuda.get_device_name(0) == "NVIDIA L4"

    assert sha256_file(protocol_path) == protocol_hash
    assert sha256_file(architecture_path) == architecture_hash
    assert sha256_file(ablation_module_path) == ablation_module_hash

    items = (
        test_data
        if task == "selection"
        else call_test_data
    )

    warmup_pool = (
        example_pool
        if task == "selection"
        else call_example_pool
    )

    dataset_sha256 = (
        dataset_hash
        if task == "selection"
        else call_dataset_hash
    )

    filename = f"nf4_{variant_id.lower()}_{task}"

    report_path = (
        ABLATION_DIR / f"{filename}.json"
    )

    checkpoint_path = (
        ABLATION_CHECKPOINT_DIR
        / f"{filename}_checkpoint.json"
    )

    metadata = {
        "variant_id": variant_id,
        "task": task,
        "precision": "NF4",
        "gpu": "NVIDIA L4",
        "protocol_sha256": protocol_hash,
        "hybrid_sha256": architecture_hash,
        "ablation_module_sha256": ablation_module_hash,
        "dataset_sha256": dataset_sha256,
        "versions": versions,
        "generation_config": model.generation_config.to_dict(),
        "quantization_config": actual_quantization.to_dict(),
        "total_samples": len(items)
    }

    # Tamamlanmış deneyleri yeniden çalıştırma.
    if report_path.exists():

        report = load_json(report_path)

        assert report["metadata"] == metadata
        assert len(report["results"]) == len(items)

        assert [
            r["id"] for r in report["results"]
        ] == [
            item["id"] for item in items
        ]

        print("\nMevcut tamamlanmış rapor:", report_path.name)

        print_gpu_summary(report)

        if variant_id == "A0":
            assert report["reference_verification"]["fully_reproduced"]

        return report

    # Yarım kalmış deney varsa geri yükle.
    rows = []
    session_history = []
    previous_wall_seconds = 0.0

    if checkpoint_path.exists():

        checkpoint = load_json(checkpoint_path)

        assert checkpoint["metadata"] == metadata

        rows = checkpoint["results"]

        session_history = checkpoint["session_history"]

        previous_wall_seconds = checkpoint[
            "active_wall_seconds"
        ]

        assert len(rows) <= len(items)

        assert [
            r["id"] for r in rows
        ] == [
            item["id"] for item in items[:len(rows)]
        ]

        for row, item in zip(rows, items):

            assert row["query"] == item["query"]

            assert (
                row["expected_tool"]
                == item["expected_tool"]
            )

        print(
            "\nCheckpoint bulundu:",
            f"{len(rows)}/{len(items)}"
        )

    starting_count = len(rows)

    variant_module = create_ablation_variant(
        variant_id
    )

    predict = (
        ablation_module.predict_selection
        if task == "selection"
        else ablation_module.predict_end_to_end
    )

    print(
        f"\n--- {variant_id} | "
        f"{GPU_VARIANTS[variant_id]['name']} ---"
    )

    print("Görev:", task)
    print("Toplam örnek:", len(items))
    print("Kalan örnek:", len(items) - starting_count)

    # Warmup: test seti kullanılmaz.
    if starting_count < len(items):

        warmup_result = predict(
            variant_module,
            warmup_pool[0]
        )

        del warmup_result

        torch.cuda.synchronize()

    session_started_at = datetime.now(
        timezone.utc
    ).isoformat()

    run_start = time.perf_counter()

    def save_checkpoint():

        elapsed = time.perf_counter() - run_start

        current_session = {
            "started_at": session_started_at,
            "gpu": torch.cuda.get_device_name(0),
            "starting_count": starting_count,
            "completed_count": len(rows),
            "new_samples": len(rows) - starting_count,
            "active_wall_seconds": elapsed
        }

        checkpoint = {
            "metadata": metadata,
            "completed_samples": len(rows),
            "active_wall_seconds": (
                previous_wall_seconds + elapsed
            ),
            "session_history": (
                session_history + [current_session]
            ),
            "results": rows
        }

        atomic_save(checkpoint_path, checkpoint)

        return checkpoint

    # Asıl deney.
    try:

        progress = tqdm(
            items[starting_count:],
            initial=starting_count,
            total=len(items),
            desc=f"{variant_id} {task}"
        )

        for item in progress:

            row = predict(
                variant_module,
                item
            )

            row = attach_reference(
                row,
                item,
                task
            )

            assert row["id"] == item["id"]

            rows.append(row)

            if len(rows) % CHECKPOINT_INTERVAL == 0:

                save_checkpoint()

        checkpoint = save_checkpoint()

    except BaseException:

        save_checkpoint()

        print(
            "\nDeney kesildi. Kaydedilen örnek:",
            len(rows)
        )

        raise

    finally:

        del variant_module

        gc.collect()

        torch.cuda.empty_cache()

    # Sonuç bütünlüğü.
    assert len(rows) == len(items)

    assert [
        r["id"] for r in rows
    ] == [
        item["id"] for item in items
    ]

    assert len({r["id"] for r in rows}) == len(items)

    metrics = gpu_metrics(rows, task)

    comparison = offline_comparison(rows, task)

    reference_verification = (
        verify_a0(rows, task)
        if variant_id == "A0"
        else None
    )

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "variant_id": variant_id,
        "variant_name": GPU_VARIANTS[variant_id]["name"],
        "task": task,
        "precision": "NF4",
        "execution": "gpu",
        "metadata": metadata,
        "protocol_sha256": protocol_hash,
        "new_model_inference": True,
        "runtime_metrics_available": True,
        "active_wall_seconds": checkpoint["active_wall_seconds"],
        "session_history": checkpoint["session_history"],
        "metrics": metrics,
        "comparison": comparison,
        "reference_verification": reference_verification,
        "per_tool": {
            tool: gpu_metrics(
                [
                    r for r in rows
                    if r["expected_tool"] == tool
                ],
                task
            )
            for tool in TOOLS
        },
        "per_difficulty": {
            difficulty: gpu_metrics(
                [
                    r for r in rows
                    if r["difficulty"] == difficulty
                ],
                task
            )
            for difficulty in ["easy", "medium", "hard"]
        },
        "results": rows
    }

    atomic_save(report_path, report)

    saved_report = load_json(report_path)

    assert saved_report == report

    assert sha256_file(architecture_path) == architecture_hash
    assert sha256_file(protocol_path) == protocol_hash

    for source_filename, expected_hash in (
        analysis["source_report_sha256"].items()
    ):

        assert sha256_file(
            RESULTS_DIR / source_filename
        ) == expected_hash

    print_gpu_summary(report)

    print("Rapor:", report_path.name)
    print("SHA256:", sha256_file(report_path))

    if variant_id == "A0":

        assert reference_verification["fully_reproduced"], (
            "A0 referans farklılığı bulundu. "
            "Diğer deneyler başlatılmadı."
        )

    return report