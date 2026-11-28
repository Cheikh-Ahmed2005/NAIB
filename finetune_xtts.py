"""
Step 2: Fine-tune XTTS v2 on Hassaniya dataset
Requires: pip install TTS torch torchaudio

Usage:
    python finetune_xtts.py --dataset dataset/ --epochs 10
"""

import os
import argparse
from pathlib import Path


def run_xtts_finetune(dataset_dir: str, output_dir: str = "output_model", epochs: int = 10):
    from trainer import Trainer, TrainerArgs
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    config = XttsConfig()
    config.load_json(
        # Use the default XTTS v2 config as starting point
        os.path.join(
            os.path.dirname(__import__("TTS").__file__),
            "tts/configs/xtts_config.json"
        )
    )

    # Dataset config
    config.datasets = [
        {
            "name": "hassaniya",
            "path": str(Path(dataset_dir).resolve()),
            "meta_file_train": "metadata.csv",
            "meta_file_val": "",
            "language": "ar",
        }
    ]

    config.batch_size = 4
    config.eval_batch_size = 2
    config.num_loader_workers = 2
    config.epochs = epochs
    config.output_path = str(output_path)

    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir="XTTS-v2/", eval=False)

    trainer = Trainer(
        TrainerArgs(
            restore_path=None,
            skip_train_epoch=False,
        ),
        config,
        output_path=str(output_path),
        model=model,
    )

    trainer.fit()
    print(f"\nFine-tuned model saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset", help="Path to dataset directory")
    parser.add_argument("--output", default="output_model", help="Output directory for fine-tuned model")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    args = parser.parse_args()

    run_xtts_finetune(args.dataset, args.output, args.epochs)
