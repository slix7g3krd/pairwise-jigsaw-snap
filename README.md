# pairwise-jigsaw-snap

## 领域

游戏、图形与多媒体

## 主题

拼图碎片的旋转包围盒与连续吸附

## 说明

旋转后包围盒、连续吸附扫掠、邻接图完成判定。

初始状态下 `game/jigsaw.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
