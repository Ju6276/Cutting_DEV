# Real 平台候选：UR10e 与桌外相机支架

更新：2026-12-04。本目录保存用户确认的新桌面布局、机器人姿态、可独立加载的 MuJoCo 场景，以及同一姿态的可复现渲染。**这是 real 场景选项，尚未成为训练或真机执行配置。**

![用户选定的平台姿态](preview.png)

## 已确认的几何和姿态

- 铝型材框架；木桌面 1200 × 1200 mm，由两块 1200 × 600 × 12 mm 板组成。
- 侧边开口 260 × 260 mm，金属安装板 260 × 260 × 15 mm 填在这里；不是另加两个跨桌支架。
- 安装板与木板底面共用铝型材支撑面，因此金属板顶面比木桌面高 **3 mm**。
- UR10e 底座居中安装在金属板上，朝向桌面内部。
- 场景世界坐标：桌面中心为 XY 原点，桌面上表面 z=0，单位米。基座位置 **[-0.470, 0, 0.003] m**，安装 yaw **−90°**。
- 用户选定的是仿真参考姿态的 **J1 +90° = 72.103866°**。示教器上的 76.79°只是工作方向参考，没有把示教器六关节全部复制进仿真。
- 初始六关节（度）：`[72.103866, -86.209901, 134.527994, -130.462159, -92.527230, 162.277423]`。精确弧度值在 [config.json](scene/config.json)，XML 的 `real_start` 保存同样的值。
- J2–J6 保留之前桌面适配后的仿真切割姿态，并不等于最早训练场景的名义关节角。

**当前安装件：**已用用户提供的[带销PLA法兰](flange/README.md)替换上方转接件，并更新ATI位置、轴向、参考原点及质量惯量。ATI +Y是朝前基准。暂留原刀架和IKEA365+刀，旧刀架按孔位相对ATI安装+90°，所以刀尖当前为ATI −X；新刀架稍后设计成刀尖朝前。新的[Nakiri](../nakiri/README.md)仍是独立资产。

**相机支架：**从新版 STEP 单独提取新增7根型材，整体移到机器人对面的 +X 桌边；上部短臂和横梁向桌外伸。使用与桌架相同的铝材外观，详细尺寸及侧视/俯视见[相机支架说明](camera_support/README.md)。当前只安装支架，没有擅自添加相机或镜头姿态。

## 文件和使用

- [scene/scene.xml](scene/scene.xml)：包含机器人、六个力矩执行器、桌板、安装板、桌架及新增相机支架碰撞包络。`scene/meshes/` 是全部依赖，使用相对路径，无需旧服务器目录。
- [scene/config.json](scene/config.json)：选定姿态、坐标约定和状态。
- [cad/platform.stp](cad/platform.stp)：用户提供的原始桌架 CAD。原 CAD 不含机器人和后来增加的金属板。
- [cad/platform_with_camera_support.stp](cad/platform_with_camera_support.stp)：2026-12-04提供的新版平台CAD；仓库保留原始摆放，场景中仅将新增支架整体转到对侧。
- [sources/platform_spec.json](sources/platform_spec.json)：CAD 尺寸与用户确认项，包含原 STEP 哈希；sources/solids.json 只保留重建碰撞包络所需的实体编号和包围盒。
- `render/*.json.gz`：选定姿态的视觉网格快照（含原桌架、机器人和仅供示意的黄瓜）；没有隐藏的旧姿态机器人。
- [sources/build_real_scene.py](sources/build_real_scene.py)：由原冻结机器人 bundle 重建的源脚本；已经打包的 XML 可以直接使用，无需重建。
- [evidence/portable_scene_check.json](evidence/portable_scene_check.json)：本次相对路径版本的重新加载和保持检查。

在仓库根目录，用已安装 MuJoCo/numpy 的 Python 检查（依赖见 requirements.txt；验证版本 MuJoCo 3.16.0）：

```bash
python hardware/real_platform/verify_scene.py
```

交互查看（支持图形显示的机器）：

```python
import mujoco
import mujoco.viewer
m = mujoco.MjModel.from_xml_path('hardware/real_platform/scene/scene.xml')
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key('real_start').id)
mujoco.mj_forward(m, d)
with mujoco.viewer.launch_passive(m, d) as viewer:
    import time
    while viewer.is_running():
        viewer.sync()
        time.sleep(0.02)  # 静态查看；不在零力矩下推进仿真
```

执行器是力矩输入，**零 ctrl 不是保持姿态命令**。`verify_scene.py` 用诊断 PD 加重力/偏置补偿保持 2 秒，不是 FDCC 测试。

重新输出已认可的视觉风格（验证版本 Blender 3.4.1，CPU、4线程；输出放 runs 外部目录也可）：

```bash
blender -b -t 4 --python hardware/real_platform/render/render.py -- --output runs/real_platform_render
```

渲染读取固定的几何快照；只修改 config.json 不会自动改变快照中的机器人姿态。若改变姿态，应重新导出机器人 FK 网格后再渲染。没有加入蓝色叠加刀或虚构连接杆。

如需从原机器人 bundle 重建物理场景，使用现有项目环境（含 SciPy），先 source scripts/env/cutting_env.sh：

```bash
python hardware/real_platform/sources/build_real_scene.py \
  --robot-bundle /dataHDD/dong/Assets/Cutting_DEV/robots/ur10e_ati_ikea_fdcc_v2 \
  --output runs/real_platform_rebuild
```

## 验证边界和来源

已检查：所有 XML 网格路径可独立解析；初始关节符合模型限位；无初始碰撞；选定关节值精确恢复；2 秒诊断保持有限、无穿透。原始检查还核对过补偿基座 yaw 与 J1 后的控制点位置一致性（该项是旧安装件记录，不代表本次刀具末端位置不变）。

未检查：完整切割轨迹、可变形食物、FDCC 耦合、新刀架安装、真机限位/线缆和碰撞安全。桌板与安装板使用实际尺寸的盒体；型材和脚轮使用保守外包络。摩擦是仿真值，未标定。木桌面与未来另放的砧板应分别测量，当前没有虚构砧板厚度。

来源：用户提供平台 STEP、安装板尺寸和摆放确认；UR10e 源自 ROS `ur_description`（[BSD 许可](licenses/universal_robot_LICENSE)），碰撞网格从现有编译模型恢复；原刀架、转接件和旧刀源自用户已有平台 bundle；视觉黄瓜源自项目既有 DiSECt 食材资产（[CC BY-NC 4.0 许可说明](licenses/CC-BY-NC-4.0.txt)）。原始许可证和限制随资产保留；新建的 Nakiri 是按照片和用户尺寸生成的近似模型，不是厂家 CAD。

当前带销法兰的检查见 [装配说明](flange/README.md)与 evidence/flange_validation.json。
