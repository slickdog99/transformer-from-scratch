from pathlib import Path

try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# On Colab, point checkpoints/logs at Drive so they survive a runtime disconnect.
# Upload/sync the whole project folder (code + tokenizer_*.json files) into this
# Drive path first, so tokenizers aren't retrained from scratch every session.
DRIVE_PROJECT_DIR = "/content/drive/MyDrive/transformer_project"

def get_config():
      return {
        "batch_size": 32,
        "num_epochs": 20,
        "lr": 10**-4,
        "seq_len": 350,
        "d_model": 512,
        "datasource": 'Helsinki-NLP/opus-100',
        "lang_src": "en",
        "lang_tgt": "hi",
        "model_folder": f"{DRIVE_PROJECT_DIR}/weights" if IN_COLAB else "weights",
        "model_basename": "tmodel_",
        "preload": "latest",
        "tokenizer_file": f"{DRIVE_PROJECT_DIR}/tokenizer_opus100_{{0}}.json" if IN_COLAB else "tokenizer_opus100_{0}.json",
        "experiment_name": f"{DRIVE_PROJECT_DIR}/runs/tmodel" if IN_COLAB else "runs/tmodel"
    }

def get_weights_file_path(config, epoch: str):
    model_folder = Path(config['model_folder'])
    return str(model_folder / f"{config['model_basename']}{epoch}.pt")

def latest_weights_file_path(config):
    model_folder = Path(config['model_folder'])
    if not model_folder.exists():
        return None
    weights_files = list(model_folder.glob(f"{config['model_basename']}*.pt"))
    if not weights_files:
        return None
    
    weights_files.sort(key=lambda p: p.stat().st_mtime)
    return str(weights_files[-1])