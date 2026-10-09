"""Finite output grammars for QA; constraints never consume gold annotations."""
from itertools import combinations


def generation_constraints(tokenizer, options, evidence_counts, mode, prompt_width,
                           max_new_tokens):
    """Build one token trie per example, with canonical ascending evidence labels.

    Enumeration is bounded: our datasets use eight candidates (256 subsets).
    Reject larger unsupported inputs rather than allocating exponentially.
    """
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError('constrained decoding requires an EOS token')
    tries = []
    longest = 0
    for choices, count in zip(options, evidence_counts):
        if mode not in ('answer-only', 'raft'):
            raise ValueError('unsupported constrained decoding mode')
        if mode == 'raft' and not 1 <= count <= 12:
            raise ValueError('constrained RAFT decoding supports 1 to 12 candidates')
        prefixes = ['']
        if mode == 'raft':
            prefixes = ['Relevant Evidence: NONE\n']
            prefixes += ['Relevant Evidence: ' + ', '.join(f'E{i}' for i in subset) + '\n'
                         for size in range(1, count + 1)
                         for subset in combinations(range(1, count + 1), size)]
        root = {}
        for prefix in prefixes:
            for answer in sorted(choices):
                ids = tokenizer(prefix + f'Answer: {answer}', add_special_tokens=False)['input_ids'] + [eos]
                longest = max(longest, len(ids))
                node = root
                for token in ids:
                    node = node.setdefault(token, {})
        tries.append(root)
    if max_new_tokens < longest:
        raise ValueError(f'constrained decoding requires --max-new-tokens >= {longest}; '
                         'use 128 for RAFT to avoid truncation')

    def allowed(batch_id, input_ids):
        generated = input_ids[prompt_width:].tolist()
        # Finished batch members can be passed back while other members continue.
        if eos in generated:
            return [eos]
        node = tries[batch_id]
        for token in generated:
            if token not in node:
                raise ValueError('generated tokens left the output grammar')
            node = node[token]
        return list(node)

    return dict(prefix_allowed_tokens_fn=allowed, eos_token_id=eos,
                forced_eos_token_id=None, forced_bos_token_id=None,
                min_length=0, min_new_tokens=0)
