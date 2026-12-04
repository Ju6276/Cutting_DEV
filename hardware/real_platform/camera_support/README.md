# 相机支架：机器人对侧，向桌外悬伸

2026-12-04。源文件为用户的 `conjunto completo (1).stp`，原件保存在[新版平台CAD](../cad/platform_with_camera_support.stp)。相比原CAD，19个实体保持不变，新增7根铝型材。仅将新增部分整体搬到机器人对面，材料外观复用原桌架的铝材。

![侧视：机器人在左，支架向右侧桌外伸出](side.png)

## 放置规则

世界坐标以桌面中心为XY原点，桌面上表面Z=0；机器人底座位于X=−470 mm，支架放在+X侧。

- 新支架整体绕铝框架中心竖轴旋转180°，不镜像、不改型材长度、不改变各零件相对关系。
- 旋转中心取框架两端安装面的中点，CAD中为 `(477.078476, 522.5)` mm。木桌面中心在X方向偏移55 mm，不能直接绕木板中心旋转后安装。
- 底部两根连接杆长240 mm；两根立柱长1090 mm；两根顶部外伸臂长350 mm；横梁长1000 mm。长度来自CAD包络，不是另行推测。
- 在当前场景中：底杆X范围490–730 mm，连接原框架外缘；立柱X范围645–690 mm，位于600 mm桌边之外。
- 顶部短臂X范围690–1040 mm；横梁X范围910–1000 mm，均在桌外。横梁中心距桌面970.5 mm，立柱最高点1033 mm。
- 原桌面、安装板、机器人六关节、已更新的PLA法兰和旧刀架均保持当前版本。

![俯视：上部横梁完整落在木桌面之外](top.png)

## 几何与仿真

`support_positioned.stp` 是已经放到场景位置的独立支架，坐标单位mm。`meshes.json.gz` 保存同一几何的米制网格，用于共用Blender渲染器。MuJoCo的7个可视网格也由此导出；每根型材单独使用固定包围盒作为保守碰撞包络，没有用一个大盒子封住整个支架内部空间。

支架固定于世界，不模拟支架振动、螺栓连接或结构承载能力。当前没有添加相机、镜头或虚构安装件。将来安装实际相机后，再设置安装变换和视场。

## 重新生成

```bash
# 需要系统FreeCAD Python模块；只提取新支架并刚性变换。
/usr/bin/python3 hardware/real_platform/camera_support/extract_step.py
# 使用项目Python安装到独立real场景。
python hardware/real_platform/camera_support/install_support.py
python hardware/real_platform/verify_scene.py
python -m pytest tests/test_real_camera_support.py tests/test_real_flange_asset.py -q
blender -b -t 4 --python hardware/real_platform/render/render.py -- --output runs/real_platform_render
```

源场景构建脚本 `sources/build_real_scene.py` 也会安装这个支架，所以重新构建不会丢失它。`placement.json` 保存源文件哈希、刚性变换及每根型材的原始/最终包络、体积和重心，便于核对。

已验证：提取数量、刚性变换、桌外方向、每根型材的碰撞包络、初始无碰撞、2秒静态保持、完整源场景重建，以及整体/侧视/俯视图。见[检查记录](../evidence/camera_support_validation.json)。这些检查不代表完整机械臂运动范围或真机安装已验证。
