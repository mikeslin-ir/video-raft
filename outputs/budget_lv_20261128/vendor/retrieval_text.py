


DEFAULT_RETRIEVAL_INSTRUCTION = (
    "Given a multiple-choice question about a video, retrieve the video clip captions "
    "that contain the evidence needed to answer it."
)


def _encode_texts(model, tokenizer, texts: list[str], args):
    import numpy as np
    import torch
    vectors = []
    for start in range(0, len(texts), args.embedding_batch_size):
        batch = tokenizer(
            texts[start:start + args.embedding_batch_size], padding=True, truncation=True,
            max_length=args.embedding_max_length, return_tensors="pt",
        ).to(args.embedding_device)
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state
            if tokenizer.padding_side == "left":
                pooled = hidden[:, -1]
            else:
                sequence_lengths = batch["attention_mask"].sum(dim=1) - 1
                pooled = hidden[
                    torch.arange(hidden.shape[0], device=hidden.device), sequence_lengths
                ]
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        vectors.append(pooled.float().cpu().numpy())
    return np.concatenate(vectors, axis=0)
