from datasets import load_dataset


def get_swe_agent_rl_dataset(
    path: str,
    split: str,
    tokenizer,
    max_length: int | None = None,
):
    dataset = load_dataset("json", data_files=path, split="train")
    dataset = dataset.map(lambda sample: {
        "problem_statement": sample.get("problem_statement", ""),
        "test_cmd": sample.get("test_cmd", ""),
        "instance_id": sample.get("instance_id", ""),
        "repo": sample.get("repo", ""),
    })

    if max_length is not None:
        dataset = dataset.filter(lambda sample: len(tokenizer.encode(sample["problem_statement"])) <= max_length)

    return dataset



