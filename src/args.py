import argparse


def int_tuple(s):
    """Parse a comma-separated string like '3,5,7' into a tuple of ints: (3, 5, 7)."""
    try:
        return tuple(int(x) for x in s.split(',') if x.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"Expected comma-separated integers, got '{s}'")


def create_parser():
    parser = argparse.ArgumentParser(
                    description='Command line arguments.',
                )
    
    # General model and inference params
    parser.add_argument('--model_idx', type=int, default=0)
    parser.add_argument('--donor_model_idx', type=int, default=None)
    parser.add_argument('--task', type=str, default=None)
    parser.add_argument('--subtask', type=str, default="")
    parser.add_argument('--num_samples', type=int, default=None)
    parser.add_argument('--max_rank', type=int, default=1000)
    parser.add_argument('--test_batch_size', type=int, default=5)
    parser.add_argument('--max_tokens', type=int, default=5)
    parser.add_argument('--slurm_job_id', type=int, default=None)

    # Activation patching args
    parser.add_argument('--cache_prompt_idx', type=int, default=0)
    parser.add_argument('--num_choices', type=int, default=2, choices=[2, 3])
    parser.add_argument('--custom_combinations', type=int_tuple, nargs='+', default=None)
    parser.add_argument('--sample_start', type=int, default=None)
    parser.add_argument('--sample_end', type=int, default=None)
    
    # Path tracing args
    parser.add_argument('--start_pos', type=int, default=9)
    parser.add_argument('--end_pos', type=int, default=-1)
    parser.add_argument('--k', type=int, default=1)

    # Dataset sample index for path tracing (iteration over samples is done in bash script)
    parser.add_argument('--tracing_sample_idx', type=int, default=0)

    # Linear probe and geometric analysis args 
    parser.add_argument('--varying', type=str, default="instructions", choices=["instructions", "labels"])
    parser.add_argument('--reduction_method', type=str, default="pca", choices=["pca", "tsne", "lda"])
    parser.add_argument('--model_component', type=str, default="resid_post", choices=["resid_post", "attn_out", "mlp"])
    parser.add_argument('--layer_for_dataset', type=int, default=0)
    parser.add_argument('--make_dataset', action="store_true")
    parser.add_argument('--do_probe', action="store_true")
    parser.add_argument('--plot_lda_clusters', action="store_true")

    # Functional comparison args
    parser.add_argument('--threshold_rank', type=int, default=1000)
    parser.add_argument('--start_layer_m1', type=int, default=0)
    parser.add_argument('--end_layer_m1', type=int, default=-1)
    parser.add_argument('--start_layer_m2', type=int, default=0)
    parser.add_argument('--end_layer_m2', type=int, default=-1)
    parser.add_argument('--src_token_t1', type=int, default=None)
    parser.add_argument('--src_token_t2', type=int, default=None)
    parser.add_argument('--comparison_axis', type=str, choices=['model', 'task'], default=None)
    parser.add_argument('--comparison_models', type=int, nargs='+', default=None)
    parser.add_argument('--top_paths_k', type=int, default=None)
    parser.add_argument('--topk_paths_only', action="store_true")

    # How to get each path transform's top-rank subspace:
    #   shared_sketch: randomized range finder with the same random test matrix for A and B (fast, scales to large hidden sizes)
    #   exact:         full SVD of each matrix (deterministic, but O(n^3) per matrix)
    parser.add_argument('--subspace_method', type=str, choices=['shared_sketch', 'exact'], default='shared_sketch')
    parser.add_argument('--sketch_seed', type=int, default=0)

    # Structural comparison experiments
    parser.add_argument('--query_tok_t1', type=int, default=None)
    parser.add_argument('--query_tok_t2', type=int, default=None)
    parser.add_argument('--k_value_1', type=int, default=None)
    parser.add_argument('--k_value_2', type=int, default=None)
    parser.add_argument('--jaccard_th', type=float, default=0.1)

    # Fine-tuning experiments
    parser.add_argument('--num_train', type=int, default=None)
    parser.add_argument('--num_epochs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--learn_rate', type=float, default=1e-5)

    # Graphing args
    parser.add_argument('--graph_name', type=str, default="graph")
    parser.add_argument('--normalize', action="store_true")
    parser.add_argument('--tasks', type=str, choices=["contrastive", "bigbench"])
    parser.add_argument('--model_group', type=str)
    parser.add_argument('--model_list', type=str, nargs='+')
    parser.add_argument('--scores_type', type=str, choices=["logits", "rank"])
    parser.add_argument('--comparison', type=str, choices=["pt-to", "pt-it", "to"])
    parser.add_argument('--base_patching', action="store_true")
    
    return parser