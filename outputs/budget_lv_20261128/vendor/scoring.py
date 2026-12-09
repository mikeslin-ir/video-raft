from types import SimpleNamespace

def score_model(c, logprobs_mode="processed_logprobs", max_logprobs=20):
    import vllm
    from vllm.lora.request import LoRARequest
    from data_script.filter_cgbench_vts import VLLMSolver
    from study import read
    from pathlib import Path

    assert vllm.__version__ == '0.11.2'
    adapter = Path(c['adapter'])
    cfg = read(adapter/'adapter_config.json')
    assert Path(cfg['base_model_name_or_path']).resolve() == Path(c['model']).resolve()
    args = SimpleNamespace(**c, revision=None, frame_caps=[c['limit_mm_per_prompt']['image']])
    solver = VLLMSolver(args, enforce_eager=True, enable_lora=True, tokenizer=str(adapter),
                        max_lora_rank=cfg['r'], logprobs_mode=logprobs_mode, max_logprobs=max_logprobs)
    return (solver.processor, solver.engine, {'lora_request':LoRARequest('qa_solver', 1, str(adapter))},
            dict(solver.runtime, logprobs_mode=logprobs_mode, max_logprobs=max_logprobs))
