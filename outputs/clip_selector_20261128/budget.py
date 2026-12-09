"""Two-card elapsed time, using the study's observed aggregate prefill throughput."""
from envstudy import ART, save


def estimate():
    n, val, test = 3229,461,922
    seconds = 9.4/8
    fit_hours = n*8*seconds/3600
    grammar = 7*val*seconds/3600
    # One cold anchor and policy per UID, then zero to 50% policy cache reuse.
    val_low = (2*val + 6*.5*val)*seconds/3600 + grammar
    val_high = 8*val*seconds/3600 + grammar
    test_hours = 6*test*2*seconds/3600
    query_minutes = (60+n/16)/60
    noise_minutes = 128*seconds/60
    fixed_hours = (query_minutes+noise_minutes+1)/60
    return dict(seconds_per_uncached_prefill=seconds,validation_sweeps=7,
                warm_cpu_minutes=[1,2],query_wall_minutes=query_minutes,
                query_gpu_hours=2*query_minutes/60,noise_scoring_minutes=noise_minutes,
                fit_training_hours=[fit_hours*124/128,fit_hours],grammar_validation_hours=grammar,
                validation_hours=[val_low,val_high],
                grpo_hours=[fit_hours*124/128+val_low,fit_hours+val_high],
                test_hours=[test_hours*.98,test_hours],analysis_cpu_minutes='<1',
                total_hours=[fixed_hours+fit_hours*124/128+val_low+.98*test_hours,
                             fixed_hours+fit_hours+val_high+test_hours],common_idle_poll_seconds=60)


if __name__=='__main__':
    b=estimate()
    save(ART/'fix1-budget.json',b)
    for stage,value in b.items():
        print(f'{stage:30} {value}')
