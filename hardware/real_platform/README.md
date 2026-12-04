# 真实平台：UR10e 与桌外相机支架

![当前平台](preview.png)

当前场景入口是 [scene/scene.xml](scene/scene.xml)，配置为 [scene/config.json](scene/config.json)。渲染、几何更新和独立场景导出都使用这套装配。

## 平台与安装

- 铝型材桌架；木桌面1200 × 1200 × 12 mm。
- 260 × 260 × 15 mm金属安装板与木板底面共用支撑面，板顶高出桌面3 mm；UR10e居中安装。
- 世界坐标原点为桌面中心、桌面上表面Z=0。机器人基座位置为 `[-0.470, 0, 0.003]` m，安装yaw为−90°。
- 仿真初始关节角（度）：`[72.103866, -86.209901, 134.527994, -130.462159, -92.527230, 162.277423]`。精确值在config与XML的`real_start`中。
- [相机支架](camera_support/README.md)位于机器人对面，顶部短臂与横梁向桌外伸，铝材外观与桌架一致。横梁中心距桌面970.5 mm。相机及镜头尚未装入。
- [PLA带销法兰](flange/README.md)使用用户的`UR_10.stl`，UR端定位销为−Y、ATI端为+X，ATI +Y是前向基准。当前刀架相对ATI旋转+90°，刀尖长度方向为ATI −X。
- 当前使用IKEA365+刀与现有刀架。[实测Nakiri](../nakiri/README.md)为尚未装入的刀具资产。

## 使用

```bash
# 检查当前场景与2秒关节保持。
python hardware/real_platform/verify_scene.py
# 导出完整可移植场景，输出目录须为空；不依赖外部旧机器人bundle。
python hardware/real_platform/sources/build_real_scene.py --output runs/real_platform_export
# 按当前场景FK刷新视觉网格，无需Git历史。
python hardware/real_platform/flange/refresh_render.py
# 整体、侧视、俯视与近景。
blender -b -t 4 --python hardware/real_platform/render/render.py -- --output runs/real_platform_render
```

场景使用力矩执行器，零控制量不是保持命令。`verify_scene.py`使用诊断PD和偏置补偿；它不是FDCC切割或真机运动验证。真机控制与实际标定见[硬件说明](../../docs/HARDWARE.md)。

## 文件

- `cad/platform_with_camera_support.stp`：当前整套平台的用户CAD；其中支架在场景里按机器人对侧、向外悬伸安装。
- `camera_support/`：当前支架的提取、放置数据和独立STEP。
- `scene/`：完整机器人、当前法兰、桌面、底座、支架及碰撞包络。
- `render/`：当前装配的渲染器和网格；机器人局部网格通过当前FK生成世界坐标网格。
- `sources/platform_spec.json`：平台尺寸与来源。
- `flange/`：当前法兰源文件、孔位检查与装配工具。
- `checksums.json`：文件校验和。

## 验证与来源

场景可独立加载；已检查初始关节限位、初始无碰撞和2秒姿态保持。型材采用逐根保守碰撞包络。完整机械臂运动范围、食物切割、支架刚度和真机安装仍需对应验证；摩擦未标定，未加入未经测量的砧板厚度。

平台和法兰来自用户CAD；UR10e来自ROS `ur_description`（[BSD许可](licenses/universal_robot_LICENSE)）；现有刀架与IKEA刀来自项目工具资产；示意黄瓜来自DiSECt资产（[CC BY-NC 4.0](licenses/CC-BY-NC-4.0.txt)）。
