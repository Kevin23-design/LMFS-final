"""Cache only data files. Do not import remote code."""

from concurrent.futures import ThreadPoolExecutor
import csv
import json
import subprocess
from pathlib import Path
from PIL import Image

raw = Path("data/raw/v2")
raw.mkdir(exist_ok=True, parents=True)
rail = "https://raw.githubusercontent.com/Mar-7th/StarRailRes/03907e798b46f9eb109a1f882055cdf49ce3d374/"
poke = "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/other/official-artwork/"
sources = {
    "rail.json": rail + "index_new/cn/characters.json",
    "species.csv": "https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv/pokemon_species_names.csv",
    "geo.parquet": "https://huggingface.co/datasets/hiyouga/geometry3k/resolve/main/data/train-00000-of-00001.parquet",
    "brain.parquet": "https://huggingface.co/datasets/ShakaRover/ChineseDatasets/resolve/main/brainteasers/train-00000-of-00001.parquet",
}


def fetch(pair):
    name, url = pair
    path = raw / name
    if path.exists():
        return
    tmp = path.with_suffix(".tmp")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "3", "--max-time", "150", url, "-o", str(tmp)], check=True
    )
    if path.suffix == ".png":
        with Image.open(tmp) as im:
            im.verify()
    tmp.replace(path)


if __name__ == "__main__":
    for pair in sources.items():
        fetch(pair)
    items = {}
    for k, x in json.loads((raw / "rail.json").read_text()).items():
        if not x["name"].startswith("{"):
            items["rail-" + k] = [x["name"].replace("•", "·"), rail + x["icon"]]
    for k, lang, name, _ in csv.reader((raw / "species.csv").open()):
        if lang == "12" and int(k) <= 151:
            items["poke-" + k] = [name, poke + k + ".png"]
    (raw / "characters.json").write_text(json.dumps(items, ensure_ascii=False, indent=2))
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, [(k + ".png", v[1]) for k, v in items.items()]))
    print(len(items), "portraits")
