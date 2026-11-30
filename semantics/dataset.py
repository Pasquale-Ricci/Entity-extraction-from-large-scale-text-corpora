from pathlib import Path

from loguru import logger
from tqdm import tqdm
from datasets import load_dataset
import typer

from semantics.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()


@app.command()
def main(
    langs : list[str] = typer.Option(..., help="Codici lingua ISO da scaricare (es. --langs it --langs en)"),
    output_dir : Path = RAW_DATA_DIR
    ):

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f'Downloading MultiNERD dataset for languages: {langs}')
    download_dataset( langs = langs, output_dir = output_dir)


def download_dataset(langs : list[str], output_dir : Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(
        'Babelscape/multinerd',
        verification_mode="no_checks",
        download_mode="force_redownload"
        )

    # Splits are downloaded for the selected languages and then converted to .parquet
    for lang in langs:
        for split_name, split_data in dataset.items():
            filtered = split_data.filter(lambda x : x["lang"] == lang)
            out_path = output_dir / f'{split_name}_{lang}.parquet'

            # The function used requires string-paths
            filtered.to_parquet(str(out_path))


if __name__ == "__main__":
    app()
