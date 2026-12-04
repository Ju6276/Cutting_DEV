# FJÄLLRÖDING Nakiri：实测尺寸模型

[完整3D模型](nakiri_visual.glb) · [Blender场景](nakiri_studio.blend) · [尺寸图](nakiri_dimensions_v5.pdf)

![最新尺寸图](nakiri_dimensions_v5.png)

![3D 外观](preview_studio.png)

## 尺寸与来源

- 用户约测：黑色手柄长 **108 mm**；较粗处椭圆长径/短径 **28/23 mm**；金属接缝处 **22/17.5 mm**。
- 长径按刀片平面内的高度，短径按厚度；较粗截面的具体位置、柄中心线、圆角和截面之间的曲线仍依据照片近似。
- 刀柄前端下沿延长线以上，刀片恒厚 **2.7 mm**；以下渐薄至刀口 **0.5 mm**。渐薄区高度约32 mm来自轮廓估算，真实磨面曲率未测，当前用线性过渡。
- [IKEA 商品页](https://www.ikea.com/de/de/p/fjaellroeding-nakiri-messer-damaszener-stahl-schwarz-20631465/)：总长320 mm、刃长180 mm；刀片高度约52 mm来自照片。
- 新刀没有接入 [real 平台场景](../real_platform/README.md)：法兰、夹持方式和刀具变换待实测/设计。不能把图中外形当成已验证的制造或安装图纸。

## 质量

按当前体积与钢7800 kg/m³、木柄1300 kg/m³估算：**271.706 g**。其中刀片149.755 g、金属过渡段28.794 g、木柄55.336 g、假设刀茎26.013 g、铆钉11.806 g。隐藏刀茎按85×3×14 mm建模，材料密度和内部构造未测。

用户提供的 **310 g** 单独保留为 `knife_user_mass_310g.urdf`，未被密度估算覆盖。`knife_density_estimate.urdf` 使用271.706 g。惯量和重心均源自近似几何；统一缩放至310 g不等于验证了真实内部质量分布。

## 文件与复现

- `nakiri_studio.blend`：可直接打开的Blender模型与布光场景，无外部纹理依赖。
- `nakiri_visual.glb`：米制可视化模型；`meshes/`：STL/OBJ、碰撞候选及外观纹理。
- `nakiri_dimensions_v5.pdf/png/svg`：尺寸图；`physical_properties.json`：尺寸来源、质量、惯量；`asset_checks.json`：验证结果。
- 坐标原点：刀尖前端x=0、刀片中面y=0、最低刀口z=0；+x朝柄尾，+y厚度，+z向上。
- 不含机器人安装变换；刚体碰撞候选不等于已经接入两种切割后端。

```bash
python -m pip install -r hardware/nakiri/requirements.txt
python hardware/nakiri/build_asset.py
python hardware/nakiri/check_asset.py
python hardware/nakiri/draw_dimensions_v5.py
blender -b -t 4 --python hardware/nakiri/render_blender.py
```

尺寸图需要中文字体：macOS默认使用STHeiti；Linux尝试Noto Sans CJK，可通过 `NAKIRI_FONT=/path/to/font` 指定。渲染已用Blender3.4.1 CPU验证。生成命令会重写本目录的生成文件；运行前保留自己的修改。

验证覆盖闭合网格、正体积、惯量、网格路径、108 mm柄长、两个椭圆截面和刀片厚度过渡。未验证机器人夹持、切割接触、真实重心。纹理是示意，不模拟67层钢材。
