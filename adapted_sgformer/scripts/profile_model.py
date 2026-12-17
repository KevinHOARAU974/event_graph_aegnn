import argparse
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from tqdm import tqdm

import json
import pandas as pd
import yaml


from adaptedsgformer.profiling.profiler import GraphProfiler
from adaptedsgformer.profiling.reporting import aggregate_flops, compute_statistics, print_statistics
from adaptedsgformer.utils import format_data
from adaptedsgformer.models.detection_models import DetectionGT

from dagr.data.ncaltech101_data import NCaltech101


def parse_args():


    parser = argparse.ArgumentParser(description="GNN Profiler")

    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--config", type=Path, required=True)

    return parser.parse_args()


@torch.inference_mode()

def profile_flops(model, loader, device, num_samples = -1, warmup=5):

    model.eval()

    results = []

    for i, data in enumerate(loader):

        if i >= warmup:
            break
        
        data = data.to(device)
        data = format_data(data)

        model(data)

    with GraphProfiler(model) as profiler:

        num_samples_tot = 0

        for i,batch in enumerate(tqdm(loader)):

            batch = batch.to(device)

            if num_samples >= 0 and num_samples_tot >= num_samples:
                break

            for i, data in enumerate(batch.to_data_list()):

                profiler.reset()

                data = format_data(data)

                model(data, return_targets=False)

                results.append({
                    "sample_id": num_samples_tot+i,
                    "total_flops": profiler.total(),
                    "flops_by_layer": profiler.compute()
                })

            num_samples_tot += batch.num_graphs

    return results

def save_results(results, output_dir, depth=2):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = [
        aggregate_flops(
            result["flops_by_layer"],
            depth=depth
        )
        for result in results
    ]

    # Per-sample results
    df = pd.DataFrame(samples).fillna(0)

    df["total_flops"] = [
        result["total_flops"]
        for result in results
    ]

    df.to_csv(
        output_dir / "flops_per_sample.csv",
        index=False
    )

    # Statistics by block
    statistics = compute_statistics(samples)

    pd.DataFrame.from_dict(
        statistics,
        orient="index"
    ).to_csv(
        output_dir / "flops_by_block.csv",
        index_label="module"
    )

    print_statistics(statistics)

    # Global statistics
    total_statistics = compute_statistics([
        {"total": result["total_flops"]}
        for result in results
    ])

    with open(output_dir / "summary.json", "w") as f:

        json.dump(total_statistics, f, indent=4)

    
def main():

    args = parse_args()

    with open(args.config, "r") as f:

        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    #Dataset and Dataloader

    dataset =  NCaltech101(Path(cfg["dataset_path"]), 'test', transform=None)
    loader = DataLoader(dataset, follow_batch=['bbox'], shuffle=False, **cfg['dataloader'])


    # Model
    checkpoint = torch.load(cfg["model_path"], map_location='cpu', weights_only=False)

    args_model = checkpoint['args']['model_params']

    model = DetectionGT(num_classes=dataset.num_classes, args=args_model, height=dataset.height, width=dataset.width, sparse=False)
    model.to(device)
    model.eval()

    if checkpoint['ema'] is not None:

        model.load_state_dict(checkpoint['ema'], strict=True)

    results = profile_flops(
        model=model,
        loader=loader,
        device=device,
        num_samples=cfg['num_samples'],
        warmup=cfg['warmup']
    )

    if not results:
        raise RuntimeError("No samples were profiled")

    save_results(
        results,
        Path(cfg['output_dir']) / args.name,
        depth=cfg['depth']
    )

if __name__ == "__main__":

    main()