from pathlib import Path
from loguru import logger
from tqdm import tqdm
from datasets import load_dataset
import typer
import json
from semantics.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()


@app.command()
def main(
    langs : list[str] = typer.Option(..., help="ISO language code to download (ex: --langs it --langs en)"),
    output_dir : Path = RAW_DATA_DIR
    ):

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f'Downloading MultiNERD dataset for languages: {langs}')
    download_dataset( langs = langs, output_dir = output_dir)


def download_dataset(langs : list[str], output_dir : Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(
        'Babelscape/multinerd',
        verification_mode="no_checks"
        # download_mode="force_redownload" In case of corrupted download can be activated   
        )

    # Splits are downloaded for the selected languages and then converted to .parquet
    for lang in langs:
        for split_name, split_data in dataset.items():
            filtered = split_data.filter(lambda x : x["lang"] == lang)
            out_path = output_dir / f'{split_name}_{lang}.parquet'

            # The function used requires string-paths
            filtered.to_parquet(str(out_path))


# Builds the processed dataset that includes the string labels for the categories
def assign_labels():
    
    # Sourcing the string labels
    with open(PROCESSED_DATA_DIR / 'labels.json', 'r') as json_file:
        labels = json.load(json_file)['MULTINERD_LABELS']

    # Getting all raw files
    file_list = list(RAW_DATA_DIR.glob('*.parquet'))
    for parquet_path in file_list:

        # Iterating only on the train set
        ds = load_dataset('parquet', data_files=str(parquet_path), split='train')
        # Getting rid of mismatching-lenghts rows
        ds = ds.filter(lambda x: len(x['tokens']) == len(x['ner_tags']))
        # Adding string label
        ds = ds.map(
            lambda x: {'ner_tag_names': [labels[idx] for idx in x['ner_tags']]}
        )

        # Saving processed file
        output_path = PROCESSED_DATA_DIR / parquet_path.name
        ds.to_parquet(str(output_path))
    

if __name__ == "__main__":
    app()
