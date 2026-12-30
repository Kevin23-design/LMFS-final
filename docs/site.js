const examples = [
  ["诗经 LoRA", "关关雎鸠，＿＿＿＿。", "用题面给出的字和标点固定位置，只补全空缺部分。复原“在河之洲”后，再检查字数和原文对齐情况。"],
  ["数学 LoRA · 图表复核", "图中两根柱子分别为 12 和 18，后者高出百分之几？", "数学分支给出主答。符合条件的图标题同时调用图表适配器复核算式，检查增量与基准量。这里应当用 6 除以 12，得到 50%。"],
  ["共享模型", "已知它是日用品，能挡雨。下一步问什么？", "保留雨伞、雨衣等候选，结合已知的肯定和否定线索排除冲突项。用“它通常穿在身上吗？”区分候选，证据充分后再猜名称。"],
  ["共享模型", "图中一条蛇被添上了脚，猜一个成语。", "从画面中提取“蛇”和“添脚”的关系，筛选四字答案“画蛇添足”。候选分歧较大时，再考虑是否值得用一次公开求助换取首字。"],
  ["共享模型", "示例里每个色块都移到了左右对称的位置。", "从示例推断变换规则，在已知输入和输出上验证水平翻转等候选。将符合示例的规则应用到新网格，检查行列数和颜色。"],
  ["共享模型", "写一个函数，返回列表中第一个不重复的数。", "生成多份 Python 实现，检查函数签名和语法，比较空列表、重复值和返回顺序等边界条件。智能体不会直接执行生成的代码。"],
  ["共享模型", "角色头像被局部遮挡，如何从备选中辨认？", "忽略遮挡色块，根据仍可见的发色、服饰、轮廓和纹理比较候选角色，再将判断映射为题目要求的选项。"],
  ["共享模型", "什么布剪不断？", "从字面含义转向多义词与谐音，比较不同提示下生成的候选。这里的“布”是“瀑布”的一部分，最终只提交简短谜底。"]
];

const choices = document.querySelectorAll(".choices button");
function select(index) {
  choices.forEach((button, i) => button.setAttribute("aria-pressed", i === index));
  const [route, question, strategy] = examples[index];
  document.querySelector("#route").textContent = route;
  document.querySelector("#question").textContent = question;
  document.querySelector("#strategy").textContent = strategy;
}
choices.forEach((button, i) => button.addEventListener("click", () => select(i)));
select(0);

const copy = document.querySelector("#copy");
copy.addEventListener("click", async () => {
  const code = document.querySelector("code");
  try {
    await navigator.clipboard.writeText(code.textContent);
    copy.textContent = "已复制";
  } catch {
    window.getSelection().selectAllChildren(code);
    copy.textContent = "已选中，请复制";
  }
  setTimeout(() => { copy.textContent = "复制命令"; }, 2200);
});
