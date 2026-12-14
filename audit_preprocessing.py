"""CPU-only post hoc audit of the exact recorded training/validation split.

Does not retrain, change normalization, or claim this was a pre-experiment pilot.
Requires the locally cached torchvision datasets and torch version in metadata.
"""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    import torch
    from torchvision.datasets import MNIST, FashionMNIST
    torch.set_num_threads(4)
    root=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset-root',type=Path,default=root.parent/'Hardware_Experiment'/'datasets')
    args=ap.parse_args()
    out={'audit_type':'post hoc CPU-only preprocessing audit','torch':torch.__version__,'datasets':{}}
    for name,cls,constants in [('mnist',MNIST,(.1307,.3081)),('fashion_mnist',FashionMNIST,(.2860,.3530))]:
        data=cls(str(args.dataset_root),train=True,download=False)
        order=torch.randperm(len(data),generator=torch.Generator().manual_seed(1234))
        train,val=order[:55000],order[55000:]
        pixels=data.data[train].float().div(255)
        out['datasets'][name]={'train_count':len(train),'validation_count':len(val),
            'training_subset_pixel_mean':pixels.mean().item(),
            'training_subset_pixel_population_std':pixels.std(correction=0).item(),
            'normalization_constants_used':constants,
            'validation_class_counts':torch.bincount(data.targets[val],minlength=10).tolist(),
            'split_indices_sha256':hashlib.sha256(train.numpy().tobytes()+val.numpy().tobytes()).hexdigest(),
            'raw_pixels_sha256':hashlib.sha256(data.data.numpy().tobytes()).hexdigest(),
            'raw_labels_sha256':hashlib.sha256(data.targets.numpy().tobytes()).hexdigest()}
        del pixels
    path=root/'analysis'/'preprocessing_audit.json'
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(path.read_text())


if __name__=='__main__':
    main()
