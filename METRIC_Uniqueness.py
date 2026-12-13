"""
Batch Uniqueness Analysis for Generated Circuits

Measures how many of the generated circuit topologies are distinct from each other.
A circuit is unique if its topology (bipartite graph with typed nodes and edges) is
not isomorphic to any circuit generated before it in the same comparison pool.
This complements METRIC_Novelty.py, which compares generated circuits against the
training set instead.

Definition:
- Unique:    first occurrence of a topology in the pool
- Duplicate: isomorphic to an earlier circuit in the pool
- Uniqueness rate = unique circuits / total circuits

Scope (--scope):
- per-type: the pool is one Inference_CIRCUIT_* directory; circuits of different
            circuit types are never compared with each other
- pooled:   the pool is every generated circuit of the run; a circuit duplicating
            one of another circuit type counts as a duplicate
- both:     report both (default)

Graph construction and isomorphism come from CORE_Graph.py, shared with
METRIC_Novelty.py. To avoid comparing all pairs, circuits are first bucketed by a
Weisfeiler-Lehman hash (isomorphic graphs always share a hash) and the exact
isomorphism check only runs inside a bucket.

Output: <output-dir>/<circuit_type>_uniqueness.json, pooled_uniqueness.json and
summary.json.
"""

import argparse
import json
import os
from pathlib import Path

import networkx as nx
from tqdm import tqdm

from CORE_Graph import create_networkx_graph, graphs_are_isomorphic
from METRIC_Novelty import find_inference_results, load_txt_directory


def graph_bucket_key(graph):
    """Isomorphism-invariant key; graphs with different keys cannot be isomorphic."""
    return nx.weisfeiler_lehman_graph_hash(
        graph, node_attr='token_type', edge_attr='edge_type')


def measure_uniqueness(items, verbose=True, desc="Checking uniqueness"):
    """
    Measure uniqueness of a pool of circuits.

    Args:
        items: list of (circuit_id, sequence). circuit_id can be any JSON-friendly
               value (an int, or a [circuit_type, int] pair for the pooled scope).
        verbose: show a progress bar

    Returns:
        Dictionary with uniqueness statistics. duplicate_pairs holds
        (duplicate_id, first_occurrence_id).
    """
    buckets = {}  # WL hash -> [(circuit_id, graph)] of unique representatives
    results = {
        'total_circuits': 0,
        'unique_circuits': 0,
        'duplicate_circuits': 0,
        'failed_circuits': 0,
        'unique_indices': [],
        'duplicate_indices': [],
        'duplicate_pairs': [],
    }

    for circuit_id, seq in tqdm(items, desc=desc, disable=not verbose):
        try:
            graph = create_networkx_graph(seq, generalize_devices=True)
            bucket = buckets.setdefault(graph_bucket_key(graph), [])
        except Exception as e:
            print(f"\nWarning: Failed to process circuit {circuit_id}: {e}")
            results['failed_circuits'] += 1
            continue

        results['total_circuits'] += 1
        match = next((rep_id for rep_id, rep in bucket
                      if graphs_are_isomorphic(graph, rep)), None)
        if match is None:
            bucket.append((circuit_id, graph))
            results['unique_circuits'] += 1
            results['unique_indices'].append(circuit_id)
        else:
            results['duplicate_circuits'] += 1
            results['duplicate_indices'].append(circuit_id)
            results['duplicate_pairs'].append((circuit_id, match))

    total = results['total_circuits']
    results['uniqueness_rate'] = results['unique_circuits'] / total if total else 0.0
    results['duplicate_rate'] = results['duplicate_circuits'] / total if total else 0.0
    return results


def save_json(results, path):
    with open(path, 'w') as f:
        json.dump(results, f, indent=2)


def print_table(title, rows, overall=None):
    print(f"\n{'='*60}")
    print(title)
    print(f"{'='*60}")
    print(f"{'Circuit Type':<40} {'Unique':>8} {'Rate':>10}")
    print('-'*60)
    for name, r in rows:
        print(f"{name:<40} {r['unique_circuits']:>8} {r['uniqueness_rate']*100:>9.2f}%")
    if overall is not None:
        print('-'*60)
        print(f"{'OVERALL':<40} {overall['unique_circuits']:>8} "
              f"{overall['uniqueness_rate']*100:>9.2f}%")
    print('='*60)


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description='Batch uniqueness analysis of generated bipartite circuit graphs'
    )
    parser.add_argument('run_dir', nargs='?', default='.',
                        help='generation run directory holding the Inference_CIRCUIT_* folders '
                             '(default: the current directory)')
    parser.add_argument('--scope', choices=['per-type', 'pooled', 'both'], default='both',
                        help='per-type: compare only within each circuit type; '
                             'pooled: compare across all circuit types; both: report both '
                             '(default: both)')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory (default: <run_dir>/uniqueness_results)')
    parser.add_argument('--pattern', type=str, default='Inference_CIRCUIT_*/',
                        help='Pattern to match inference directories')
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = os.path.join(args.run_dir, 'uniqueness_results')

    inference_dirs = find_inference_results(args.run_dir, pattern=args.pattern)
    if not inference_dirs:
        print(f"No inference directories matching {args.pattern} in {args.run_dir}")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Found {len(inference_dirs)} inference result directories")

    # Load every circuit type once; both scopes work from the same sequences.
    sequences_by_type = {}
    for dir_path, query_path in inference_dirs:
        circuit_type = Path(dir_path).name.replace('Inference_CIRCUIT_', '').replace('_masked', '')
        sequences_by_type[circuit_type] = load_txt_directory(query_path)
        print(f"{circuit_type}: loaded {len(sequences_by_type[circuit_type])} sequences")

    summary = {'scope': args.scope}

    if args.scope in ('per-type', 'both'):
        per_type = {}
        for circuit_type, items in sequences_by_type.items():
            res = measure_uniqueness(items, desc=f"Uniqueness [{circuit_type}]")
            per_type[circuit_type] = res
            save_json(res, os.path.join(args.output_dir, f"{circuit_type}_uniqueness.json"))

        total = sum(r['total_circuits'] for r in per_type.values())
        unique = sum(r['unique_circuits'] for r in per_type.values())
        overall = {'total_circuits': total, 'unique_circuits': unique,
                   'uniqueness_rate': unique / total if total else 0.0}
        print_table("UNIQUENESS PER CIRCUIT TYPE", sorted(per_type.items()), overall)
        summary['per_type'] = {
            'results_by_circuit_type': {
                t: {k: r[k] for k in ('total_circuits', 'unique_circuits',
                                      'duplicate_circuits', 'uniqueness_rate')}
                for t, r in sorted(per_type.items())},
            'overall': overall,
        }

    if args.scope in ('pooled', 'both'):
        pooled_items = [([t, idx], seq)
                        for t, items in sequences_by_type.items() for idx, seq in items]
        res = measure_uniqueness(pooled_items, desc="Uniqueness [pooled]")
        save_json(res, os.path.join(args.output_dir, 'pooled_uniqueness.json'))
        print_table("UNIQUENESS POOLED ACROSS ALL CIRCUIT TYPES", [], res)
        summary['pooled'] = {k: res[k] for k in ('total_circuits', 'unique_circuits',
                                                 'duplicate_circuits', 'uniqueness_rate')}

    summary_file = os.path.join(args.output_dir, 'summary.json')
    save_json(summary, summary_file)
    print(f"\nSummary saved to: {summary_file}")
    print(f"Individual results saved to: {args.output_dir}/")


if __name__ == '__main__':
    main()
