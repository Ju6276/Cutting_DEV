# 带定位销的 UR10e → ATI Mini45 转接法兰

2026-12-01，原始文件为用户提供的 `UR_10.stl`，保留原始毫米坐标与文件字节；材料由用户确认是 **PLA 打印**。本次只替换 real 场景上方转接法兰，保留原刀架、原刀和六关节姿态，不替换训练平台或 ROS 真机配置。

![装配近景](assembly.png)

## 孔位和轴向

![三个接口孔位核对](alignment.png)

- UR 贴合面：STL z=−15 mm。UR 端定位销中心 `(0, −25)` mm，对应 UR **−Y**；4个安装孔位于直径50 mm的分布圆、45°+90°间隔。
- ATI 贴合面：STL z=48 mm；两安装面相距 **63 mm**。ATI 端销中心约 `(+19.62, 0)` mm，对应 ATI **+X**；6个安装孔位于直径39.24 mm的分布圆。
- STL 转为米后沿工具 +Z 平移15 mm，使UR贴合面落在tool0的z=0。不能把STL最低点−19 mm当作贴合面：最下方4 mm是销和定位凸台。
- 用户所说的 UR 轴以物理工具输出面/tool0 为基准；ROS里名为 `flange` 的辅助帧方向不同，不能仅按名称套用。
- ATI 的 +X/+Y 与这个新法兰的 +X/+Y 对齐；**ATI +Y 是朝桌面前方的基准**。
- 旧刀架保持相对 ATI 的 **+90°** 安装角，其6个螺孔匹配Mini45工具侧的直径28.2 mm孔圆。此时旧刀尖长度方向为 **ATI −X**。这是用户确认的暂时保留方案；后续新刀架才让刀尖朝 ATI +Y。没有修改旧刀架孔位或增加它没有的销。

参考：[UR10e机械接口手册](https://s3-eu-west-1.amazonaws.com/ur-support-site/216442/711-039-00_UR10e_User_Manual_en_Global.pdf)、[ATI Mini45-E 图纸9230-05-1315](https://www.ati-ia.com/app_content/Documents/9230-05-1315.auto.pdf)。位置数值来自STL截面拟合，与图纸的名义孔圆及方向对照，详见 [alignment.json](alignment.json)。接收端使用现有几何包络，并未取得带所有孔的实物CAD；这里验证的是孔中心、安装面和轴向，不是螺纹、加工公差、螺栓长度或实际装配认证。

## 仿真同步修改

- 旧法兰网格被新STL替换，原始输入保存在本目录；更新质量和惯量，估算实心PLA密度1240 kg/m³、体积约91.55 cm³、质量约 **113.5 g**。真实填充率和打印后称重尚未测量。
- ATI整体因转接件长度增加而沿工具轴移动1 mm。感知帧的朝向不再沿用旧的暂定−90°。
- 按上述ATI图纸，感知参考原点位于安装面下游3.5 mm，距工具面12.2 mm。`ati_sensing_frame` 和 `knife_mount` 的平移分别调整，旧刀架仍落在真实工具安装面，不靠移动外观掩盖变换差异。
- 渲染快照用新旧FK变换更新，法兰使用原STL三角面，没有补画连接杆。初始刀具位置因正确装配发生变化，不再视为原黄瓜切割起点。
- 此候选仍未接入FDCC切割、传感器数据或真机运动。更换安装件后，真机TCP、负载、重心和传感器坐标变换需重新核对。

## 重建和检查

在项目Python环境安装 `../requirements.txt`；绘制孔位图另需matplotlib。

```bash
python hardware/real_platform/flange/install_flange.py
python hardware/real_platform/verify_scene.py
python -m pytest tests/test_real_flange_asset.py -q
python hardware/real_platform/flange/plot_alignment.py
```

`sources/build_real_scene.py` 的当前输出也自动安装此新法兰，并对最终装配重新检查。`flange/refresh_render.py` 从Git提交8d8010b的原快照和新旧FK重算视觉网格，需要包含该提交的Git历史；重复运行不会累计旋转。渲染入口仍是 `render/render.py`，近景入口为：

```bash
blender -b -t 4 --python hardware/real_platform/flange/render_close.py -- --render-dir runs/real_platform_render
```

近景读取上一条标准渲染生成的 `real_platform.blend`。坐标图为核对图，箭头不是物理组件。

本次验证：GPU9 主仓库825项通过、6项跳过，后端48项通过；包含3项法兰网格/坐标/质量检查。独立场景重新构建、初始无碰撞及2秒姿态保持也通过。记录见 [flange_validation.json](../evidence/flange_validation.json)。
