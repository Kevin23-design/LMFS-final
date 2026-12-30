"""Fetch data only. Do not import or run downloaded programs."""

import concurrent.futures
import json
from pathlib import Path
import subprocess
from PIL import Image

raw = Path("data/raw")
base = "https://raw.githubusercontent.com/"
sources = {
    "poems.json": base + "chinese-poetry/chinese-poetry/master/%E8%AF%97%E7%BB%8F/shijing.json",
    "mbpp.jsonl": base + "google-research/google-research/master/mbpp/mbpp.jsonl",
    "arc.zip": "https://codeload.github.com/arcprize/ARC-AGI-2/zip/f3283f727488ad98fe575ea6a5ac981e4a188e49",
    "genshin.json": "https://api.github.com/repos/genshindev/api/git/trees/f0014c3389bcf7969bde19a9d7c53837a2b3ce18?recursive=1",
}


def fetch(item):
    name, url = item
    path = raw / name
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(
            ["curl", "--max-time", "60", "--retry", "2", "-fsSL", url, "-o", str(tmp)], check=True
        )
        if name.startswith("faces/"):
            with Image.open(tmp) as im:
                im.verify()
        tmp.replace(path)


if __name__ == "__main__":
    for pair in sources.items():
        fetch(pair)
    tree = json.loads((raw / "genshin.json").read_text())
    dirs = sorted(
        x["path"].split("/")[3]
        for x in tree["tree"]
        if x["path"].startswith("assets/images/characters/")
        and x["path"].endswith("/icon-big")
        and "traveler-" not in x["path"]
    )
    names = "阿贝多 艾尔海森 埃洛伊 安柏 荒泷一斗 阿蕾奇诺 神里绫华 神里绫人 白术 芭芭拉 北斗 班尼特 坎蒂丝 夏洛蒂 恰斯卡 夏沃蕾 千织 重云 茜特菈莉 克洛琳德 柯莱 赛诺 迪希雅 迪卢克 迪奥娜 多莉 艾梅莉埃 优菈 珐露珊 菲谢尔 菲米尼 芙宁娜 嘉明 甘雨 五郎 胡桃 琴 卡齐娜 凯亚 卡维 枫原万叶 刻晴 基尼奇 绮良良 可莉 珊瑚宫心海 久岐忍 莱依拉 丽莎 琳妮特 林尼 玛薇卡 米卡 莫娜 玛拉妮 纳西妲 娜维娅 那维莱特 妮露 凝光 诺艾尔 欧洛伦 七七 雷电将军 雷泽 罗莎莉亚 九条裟罗 早柚 赛索斯 申鹤 鹿野院平藏 希格雯 砂糖 达达利亚 托马 提纳里 温迪 流浪者 莱欧斯利 香菱 闲云 魈 希诺宁 行秋 辛焱 八重神子 烟绯 瑶瑶 夜兰 宵宫 云堇 钟离".split()
    mapping = dict(zip(dirs, names, strict=True))
    del mapping["diluc"]
    (raw / "names.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2))
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(
            pool.map(
                fetch,
                [
                    (
                        f"faces/{k}.img",
                        base
                        + f"genshindev/api/{tree['sha']}/assets/images/characters/{k}/icon-big",
                    )
                    for k in mapping
                ],
            )
        )
